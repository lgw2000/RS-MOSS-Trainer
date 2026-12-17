"""One FlashAttention dKV producer per head group, followed by dQ."""

import ctypes as ct
from pathlib import Path

import torch

from rs_moss.det import Waves, check, scale

from .dq_tiles import run


class Producer(Waves):
    def __init__(self, kernel):
        self.__dict__.update(kernel.__dict__)
        self.config = (1, 64, 64, 8, 1, 64, 4, 4, True)
        self.prod = ct.CDLL(str(Path(__file__).resolve().parents[1] / "build" / "ada_dstream.so"))
        info = (ct.c_int * 4)()
        self.prod.setup.argtypes = self.mod.setup.argtypes
        check(self.prod.setup(info))
        if tuple(info[:2]) != (98304, 256) or info[2] < 1:
            raise RuntimeError("incompatible Ada dS resource requirements")
        self.prod.bwd.argtypes = [*self.mod.bwd.argtypes[:-1], ct.c_int, ct.c_void_p]
        self.prod.bwd.restype = ct.c_int

    def __call__(self, q, k, v, dy, o, lse, mode=3):
        if mode != 3:
            raise ValueError(mode)
        n = q.shape[2]
        if not self.compatible(q, k, v, dy, o, lse) or n > 4224:
            raise ValueError("unexpected streamed attention shape")
        nr = (n + 127) // 128 * 128
        out = tuple(
            torch.empty((1, n, 24, 128), device=q.device, dtype=q.dtype).transpose(1, 2)
            for _ in range(3)
        )
        dot = torch.empty((24, nr), device=q.device, dtype=torch.float32)
        ds = torch.empty((1, nr, nr), device=q.device, dtype=q.dtype)
        values = (q, k, v, dy, o, lse, *out, ds, dot)
        ptrs = (ct.c_void_p * len(values))(*(t.data_ptr() for t in values))
        strides = (ct.c_longlong * 18)(*(s for t in values[:9] for s in t.stride()[1:3]))
        stream = torch.cuda.current_stream().cuda_stream
        check(self.mod.bwd(ptrs, strides, n, scale, 4, stream))
        for start in range(24):
            check(self.prod.bwd(ptrs, strides, n, scale, start, 1, stream))
            # Consume the single-head scratch tile on the same stream before reuse.
            run(ds, k, out[0], n, nr, start, self.splits, (1, 8, 4))
        return out
