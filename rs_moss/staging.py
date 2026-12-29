"""Stage FFN-up and optionally Q/K/V per block for a single forward/backward pair.

The two dedicated streams only move the selected activation. Their CPU
buffers have the lifetime of the experiment, not the activation graph.
"""
from contextlib import contextmanager
from pathlib import Path
import torch


def _container_room(root=Path("/sys/fs/cgroup")):
    """Bytes left under a container memory limit, or None. /proc/meminfo shows the whole server."""
    for folder, limit, used, cache in (
        (root, "memory.max", "memory.current", "inactive_file"),
        (root / "memory", "memory.limit_in_bytes", "memory.usage_in_bytes", "total_inactive_file"),
    ):
        try:
            cap = (folder / limit).read_text().strip()
            if cap == "max":
                return None
            stat = dict(line.split() for line in (folder / "memory.stat").read_text().splitlines())
            # File cache is reclaimed before the limit is enforced.
            return max(0, int(cap) - int((folder / used).read_text()) + int(stat.get(cache, 0)))
        except OSError:
            continue
    return None


def available():
    for line in Path('/proc/meminfo').read_text().splitlines():
        if line.startswith('MemAvailable:'):
            free = int(line.split()[1]) * 1024
            room = _container_room()
            return free if room is None else min(free, room)
    raise RuntimeError("unable to check host headroom")


class Store:
    blocks = 42
    max_rows = 4608
    width = 16384

    def __init__(self, device, hits, mode, groups=None):
        if mode not in ('host', 'qkv'):
            raise ValueError(mode)
        self.device, self.hits = device, hits
        self.widths = (3072, 3072, 3072, self.width) if mode == 'qkv' else (self.width,)
        self.out = torch.cuda.Stream(device=device)
        self.back = torch.cuda.Stream(device=device)
        self.active = {}
        self.pending = None
        self.forward_index = 0
        self.next_backward = -1
        self.target = None
        self.pool = []
        cap = self.max_rows * sum(self.widths)
        # Amortize the host allocator's power-of-two rounding across blocks.
        # Exact sizes are used with pinned_max_round_threshold_mb (see train.py).
        for count in groups or ((18, 18, 4, 1) if mode == "qkv" else (27, 13, 1)):
            if available() < (10 << 30) + (1 << (count * cap * 2 - 1).bit_length()):
                raise MemoryError("too little available memory for another pinned block")
            self.pool.extend(torch.empty((count, cap), dtype=torch.bfloat16,
                                         pin_memory=True).unbind(0))
        self.slots = [torch.empty(cap, dtype=torch.bfloat16, device=device) for _ in range(2)]
        self.hits['pinned_MiB'] = len(self.pool) * cap * 2 // (1 << 20)

    def keep(self, rhs, result):
        if rhs.shape != (3072, self.width) and not (len(self.widths) == 4 and rhs.shape == (3072, 3072)):
            return False
        if self.target is not None:
            raise RuntimeError("previous result not packed")
        self.target = result.data_ptr()
        return True

    @contextmanager
    def hooks(self, i, x):
        if self.forward_index != i or self.next_backward != -1 or self.target is not None:
            raise RuntimeError("requires one complete backward pass per forward")
        if i == 0:
            if self.active or self.pending:
                raise RuntimeError("unfinished transfers")
            self.out.wait_stream(self.back)
            self.main = torch.cuda.current_stream(self.device)
        if x.shape[0] != 1 or x.shape[1] > self.max_rows:
            raise ValueError("unexpected bucket size")
        self.part = 0
        self.offset = 0
        self.rows = x.shape[1]
        with torch.autograd.graph.saved_tensors_hooks(lambda t: self.pack(i, t), self.unpack):
            yield
        if self.target is not None or self.part != len(self.widths) or (i < self.blocks-1 and i not in self.active):
            raise RuntimeError("the FFN result was not packed")

    def check(self, t):
        if not (t.dtype == torch.bfloat16 and t.ndim == 2 and t.size(1) == self.widths[self.part]
                and t.is_contiguous() and t.is_cuda and t.size(0) == self.rows):
            raise ValueError("expected contiguous BF16 block output")

    def pack(self, i, t):
        if self.target is None or t.data_ptr() != self.target:
            return t.detach()
        self.target = None
        self.check(t)
        self.part += 1
        if i == self.blocks-1:
            # Keep the last result on GPU to start backward immediately.
            self.hits['gpu_up' if t.size(1) == self.width else 'gpu_qkv'] += 1
            return t.detach()
        # Hold one source until a stream wait makes reuse by the main stream safe.
        if self.pending is not None:
            self.main.wait_event(self.pending[0])
            self.pending = None
        self.out.wait_stream(self.main)
        source = t.detach()
        start = self.offset
        self.offset += t.numel()
        cpu = self.pool[i][start:self.offset].view_as(t)
        with torch.cuda.stream(self.out):
            cpu.copy_(source, non_blocking=True)
            written = self.out.record_event()
        self.pending = (written, source)
        if self.part == len(self.widths):
            # All writes share a stream. The last event covers the whole block.
            self.active[i] = (written, self.pool[i][:self.offset])
        self.hits['d2h'] += 1
        self.hits['bytes_each_direction'] += t.nbytes
        return i, start, self.offset, t.shape

    def finish(self, i, y):
        self.forward_index += 1
        if i == self.blocks-1:
            self.main.wait_event(self.pending[0])
            self.pending = None
            self.next_backward = i

        def prefetch(grad):
            if i != self.next_backward or self.main != torch.cuda.current_stream(self.device):
                raise RuntimeError("unexpected backward order/stream")
            self.next_backward -= 1
            if i == 0:
                self.forward_index = 0
                return grad
            j = i-1
            written, cpu = self.active[j]
            device = self.slots[j % 2][:cpu.numel()].view_as(cpu)
            # The previous consumer of this slot (block j+2) is now finished.
            self.back.wait_stream(self.main)
            self.back.wait_event(written)
            with torch.cuda.stream(self.back):
                device.copy_(cpu, non_blocking=True)
                event = self.back.record_event()
            self.active[j] = (event, device)
            self.hits['h2d'] += 1
            return grad

        y.register_hook(prefetch)

    def unpack(self, value):
        if isinstance(value, torch.Tensor):
            return value
        i, start, stop, shape = value
        ready, device = self.active[i]
        if not device.is_cuda or torch.cuda.current_stream(self.device) != self.main:
            raise RuntimeError("missing prefetch")
        if ready is not None:
            self.main.wait_event(ready)
        if stop == device.numel():
            self.active.pop(i)
            self.hits['up_reused'] += 1
        else:
            self.hits['qkv_reused'] += 1
        return device[start:stop].view(shape)

    def close(self):
        self.out.synchronize()
        self.back.synchronize()
        self.active.clear()
        self.pending = None
        self.pool.clear()
        self.slots.clear()
