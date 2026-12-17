"""Exercise the standalone codec on raw bit patterns. No model or data required."""
import json
import sys
from pathlib import Path

import torch

from rs_packets import TensorStore


def bits(t):
    return t.contiguous().reshape(-1).view(torch.uint8)


def check(store, dtype, host):
    expected = torch.arange(65536, device=store.device, dtype=torch.int32).short().view(dtype)
    src = expected.clone()
    full = store.pack(src, host=host)
    src.zero_()
    assert full.stored < full.nbytes and all(c.layout is not None for c in full.chunks)
    assert all(seg.is_pinned() if host else seg.is_cuda for c in full.chunks for seg in c.segments)
    assert torch.equal(bits(store.unpack(full)), bits(expected))
    # Force the escape path including warp lanes 0 and 31 and the raw fallback.
    extreme = 0x7fc1 if dtype == torch.bfloat16 else 0x7e81
    normal = 0x7e00 if dtype == torch.bfloat16 else 0x7800
    scarce = torch.full((9,128), normal, dtype=torch.int16, device=store.device)
    scarce[:, [0,1,31,32,61,63,64,95,96,127]] = 1
    scarce[:, [2,3]] = extreme
    sparse = store.pack(scarce.view(dtype), host=host)
    assert all(p.layout is not None for p in sparse.chunks)
    assert sum(p.layout.exceptions for p in sparse.chunks) == 90
    assert torch.equal(bits(store.unpack(sparse)), bits(scarce))
    noisy = torch.zeros((32,128), dtype=torch.int16, device=store.device)
    noisy[:,0] = extreme
    fallback = store.pack(noisy.view(dtype), host=host)
    assert fallback.stored == fallback.nbytes and all(p.layout is None for p in fallback.chunks)
    assert torch.equal(bits(store.unpack(fallback)), bits(noisy))
    # Mixed raw, encoded and trailing data in one packet. Reuse encoder scratch.
    mixed = torch.cat((expected[:4096], noisy.view(dtype).flatten(), expected[1:254]))
    split = store.pack(mixed, host=host)
    assert [p.layout is not None for p in split.chunks] == [True,False,True,False]
    cases = [expected[:n] for n in (0,1,127,128,129,255,256,1023,1024,1025,4095,4096,4097)]
    cases += [expected[0],expected[1:2049], expected.reshape(128,-1).t(),
              expected[:1].expand(1,500), expected.reshape(-1,1)[:256:2]]
    cases.append(torch.randn(257, 97, dtype=dtype, device=store.device).requires_grad_())
    for x in cases:
        p = store.pack(x, host=host)
        y = store.unpack(p)
        assert y.shape == x.shape and y.dtype == x.dtype and not y.requires_grad
        assert torch.equal(bits(x.detach()), bits(y)) and p.stored <= p.nbytes == x.nbytes
    assert torch.equal(bits(store.unpack(split)), bits(mixed))
    side = torch.cuda.Stream()
    with torch.cuda.stream(side):
        try:
            store.unpack(full)
        except RuntimeError:
            pass
        else:
            raise AssertionError('wrong stream accepted')
        y = TensorStore(8192).unpack(full)
    store.stream.wait_stream(side)
    assert torch.equal(bits(y), bits(expected))
    return dict(dtype=str(dtype), host=host, exhaustive=expected.numel(),
                shape_tests=len(cases), escapes=90, mixed=True, fallback=True,
                cross_stream=True, exact=True)


def main():
    torch.manual_seed(42)
    store = TensorStore(8192)
    runs = [check(store, dt, host) for dt in (torch.bfloat16,torch.float16) for host in (False,True)]
    for dt in (torch.float32,torch.float64,torch.int64,torch.uint8,torch.bool):
        for host in (False,True):
            x = torch.arange(8193, device=store.device).to(dt)
            p = store.pack(x, host=host)
            assert p.stored == x.nbytes and torch.equal(bits(store.unpack(p)), bits(x))
    torch.cuda.synchronize()
    data = dict(gpu=torch.cuda.get_device_name(), raw_tests=10, runs=runs)
    Path(sys.argv[1]).write_text(json.dumps(data, indent=2)+"\n")
    print(data)


if __name__ == '__main__':
    main()
