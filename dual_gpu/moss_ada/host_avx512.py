"""Optional Linux CPU kernel for the flat MOSS host optimizer."""
import ctypes as c
import math
import os
from pathlib import Path
import subprocess
import tempfile

import torch


class NativeAdam:
    def __init__(self):
        flags = Path('/proc/cpuinfo').read_text().split('\n\n')[0].split()
        if {'avx512f', 'avx512bw'} <= set(flags):
            isa = ['-mavx512f', '-mavx512bw']
        elif {'avx2', 'fma'} <= set(flags):
            isa = ['-mavx2', '-mfma']
        else:
            raise RuntimeError('Host Adam needs AVX-512 F + BW or AVX2 + FMA')
        isa = os.getenv('RS_HOST_ISA', '').split() or isa  # tests build AVX2 on AVX-512 hosts
        with tempfile.TemporaryDirectory() as tmp:
            lib = tmp + '/adam.so'
            subprocess.run(['gcc', '-O3', '-shared', '-fPIC', '-fopenmp',
                            *isa, '-ffp-contract=off',
                            str(Path(__file__).with_suffix('.c')), '-o', lib, '-lm'], check=True)
            dll = c.CDLL(lib)
        self.fn, self.rows = dll.adam_pack, dll.row_norms
        self.fn.argtypes = [c.c_void_p]*5 + [c.c_size_t, c.c_int] + [c.c_float]*5
        self.rows.argtypes = [c.c_void_p]*2 + [c.c_size_t]*2 + [c.c_int, c.c_float]
        self.fn.restype = self.rows.restype = None

    def row_norms(self, g, row, count):
        out = torch.empty(g.numel()//row)
        self.rows(g.data_ptr(), out.data_ptr(), len(out), row, torch.get_num_threads(), count)
        return out

    def __call__(self, w, m, v, g, dest, scale, step, lr, count=1):
        if w.numel() % 32 or any(
                t.device.type != 'cpu' or t.shape != w.shape or t.dtype != dtype
                or not t.is_contiguous() or t.is_neg()
                for t, dtype in [(x, torch.float32) for x in (w, m, v, g)]
                + ([(dest, torch.bfloat16)] if dest is not None else [])):
            raise ValueError('Expected equal contiguous CPU buffers, FP32 with optional BF16 output')
        self.fn(w.data_ptr(), m.data_ptr(), v.data_ptr(), g.data_ptr(),
                dest.data_ptr() if dest is not None else None,
                w.numel(), torch.get_num_threads(), count, float(scale) if scale is not None else 1.,
                1-lr*.01, lr/(1-.9**step), math.sqrt(1-.999**step))
