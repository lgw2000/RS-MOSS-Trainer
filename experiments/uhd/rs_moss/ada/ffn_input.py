"""Check fused FFN input gradients against the reference on the first use of each shape."""

import torch

from .matmul import mm
from .rank32 import expand
from .skin_epilogue import project


def run(g, wt, dh, d, cfg):
    return project(g, wt, dh, d, False, None, None, cfg)


class CheckedInput:
    """Only the two non-square shapes share the unsplit reference accumulation."""

    def __init__(self):
        self.allowed = {}
        self.hits = None

    def __call__(self, x, w, h, d):
        def ref():
            return expand(mm(x, w), h, d, False)

        m = x.size(0)
        if (
            m not in (4046, 4047)
            or x.size(1) != 16384
            or not x.is_cuda
            or torch.cuda.get_device_capability(x.device) != (8, 9)
        ):
            self.hits["input_dx_stock"] += 1
            return ref()
        key = (x.device, m)
        if self.allowed.get(key, True):
            y = run(x, w, h, d, (128, 256, 32, 8, 3, 16))
            if key not in self.allowed:
                old = ref()
                self.allowed[key] = torch.equal(y.view(torch.int16), old.view(torch.int16))
                self.hits["input_dx_checks"] += 1
                if not self.allowed[key]:
                    self.hits["input_dx_rejected"] += 1
                    return old
            self.hits["input_dx_fused"] += 1
            return y
        self.hits["input_dx_stock"] += 1
        return ref()
