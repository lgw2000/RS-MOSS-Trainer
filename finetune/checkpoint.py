"""Write safetensors one tensor at a time. Same bytes as safetensors.torch.save_file."""
from concurrent.futures import ThreadPoolExecutor
import json
import mmap
import os
import struct
import warnings

from safetensors import safe_open
import torch

# safetensors sorts by descending alignment, then by name.
CODES = {torch.float32: (0, "F32"), torch.bfloat16: (1, "BF16"), torch.uint8: (2, "U8")}
CHUNK = 16 << 20


def _header(specs, meta):
    head, offsets, end = {"__metadata__": meta}, {}, 0
    for name, dtype, shape in sorted(specs, key=lambda s: (CODES[s[1]][0], s[0])):
        size = torch.Size(shape).numel() * dtype.itemsize
        head[name] = {"dtype": CODES[dtype][1], "shape": list(shape), "data_offsets": [end, end + size]}
        offsets[name] = end
        end += size
    raw = json.dumps(head, separators=(",", ":"), ensure_ascii=False).encode()
    raw += b" " * (-len(raw) % 8)
    return struct.pack("<Q", len(raw)) + raw, offsets, end


def _bytes(t):
    with warnings.catch_warnings():
        # The read-back mapping is read-only and never written through.
        warnings.filterwarnings("ignore", message=".*not writable.*")
        return torch.frombuffer(t, dtype=torch.uint8)


def _write(fd, base, name, t):
    if not t.numel():
        return
    data = memoryview(t.contiguous().reshape(-1).view(torch.uint8).numpy())
    done = 0
    while done < len(data):
        done += os.pwrite(fd, data[done:done + CHUNK], base + done)
    start = base // mmap.PAGESIZE * mmap.PAGESIZE
    with mmap.mmap(fd, base - start + len(data), mmap.MAP_PRIVATE, mmap.PROT_READ, offset=start) as back:
        view = memoryview(back)[base - start:]
        same = torch.equal(_bytes(view), _bytes(data))
        view.release()
    if not same:
        raise ValueError(f"Checkpoint write mismatch: {name}")


def save_stream(path, specs, tensors, meta):
    """specs lists every (name, dtype, shape). tensors yields the matching
    (name, CPU tensor) pairs in any order. At most two of them are alive."""
    if path.exists():
        raise FileExistsError(path)
    specs = list(specs)
    want = {name: (dtype, torch.Size(shape)) for name, dtype, shape in specs}
    if len(want) != len(specs):
        raise ValueError("Duplicate tensor names")
    head, offsets, size = _header(specs, meta)
    tmp = path.with_suffix(".partial")
    fd = os.open(tmp, os.O_RDWR | os.O_CREAT | os.O_TRUNC, 0o600)
    try:
        # A full disk fails here, not after minutes of writing.
        os.posix_fallocate(fd, 0, len(head) + size)
        os.pwrite(fd, head, 0)
        with ThreadPoolExecutor(1) as pool:
            job = None
            for name, t in tensors:
                if want.pop(name, None) != (t.dtype, t.shape):
                    raise ValueError(f"Unexpected tensor {name}")
                if job:
                    job.result()
                job = pool.submit(_write, fd, len(head) + offsets[name], name, t)
            if job:
                job.result()
        if want:
            raise ValueError(f"Missing tensors {list(want)[:3]}")
        os.fsync(fd)
    finally:
        os.close(fd)
    with safe_open(tmp, framework="pt") as f:
        if set(f.keys()) != offsets.keys() or f.metadata() != meta:
            raise ValueError("Checkpoint header mismatch")
    os.rename(tmp, path)
    folder = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(folder)
    finally:
        os.close(folder)
