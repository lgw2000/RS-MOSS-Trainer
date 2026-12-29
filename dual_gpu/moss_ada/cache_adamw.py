"""Tiled CPU master update for flat MOSS LoRA parameters."""
from contextlib import nullcontext

import torch


def flat_norm(grad, count=1, native=None, row=1 << 14):
    """L2 norm of a flat gradient. PyTorch reduces a 1D CPU tensor on one thread
    into eight FP32 lanes, over 1% low at 100M elements. Reduce short rows."""
    end = grad.numel()//row*row
    parts = [native.row_norms(grad[:end], row, count) if native else
             torch.linalg.vector_norm(grad[:end].view(-1, row), dim=1)]
    if end < grad.numel():
        parts.append(torch.linalg.vector_norm(grad[end:]/count).view(1))
    return torch.linalg.vector_norm(torch.cat(parts))


class CacheAdamW:
    def __init__(self, weights, lr, tile=1 << 20, avx512=False):
        self.w = weights.detach()
        self.lr = lr
        self.tile = tile
        self.m = torch.zeros_like(self.w)
        self.v = torch.zeros_like(self.w)
        self.step = torch.zeros((), dtype=torch.float32)
        self.hip = None
        self.native = None
        if avx512:
            from host_avx512 import NativeAdam
            self.native = NativeAdam()
        self.blocks = list(zip(*(t.split(tile) for t in (self.w, self.m, self.v))))

    @torch.no_grad()
    def update(self, grad, count, clip, dest=None, radeon=None):
        # The native kernel divides in its own registers and leaves grad alone.
        fused = self.native and self.tile % 64 == 0 and not self.hip
        if not fused:
            grad.div_(count)
        scale = None
        if clip:
            norm = flat_norm(grad, count if fused else 1, self.native if fused else None)
            if not norm.isfinite():
                raise RuntimeError('Nonfinite gradient norm')
            scale = (clip / (norm + 1e-6)).clamp(max=1.)
        self.step.add_(1)
        # Dispatch one prefix to Mesa while CPU updates the remaining blocks.
        prefix = 0
        if dest is not None and radeon is not None and radeon.direct:
            prefix = (self.w.numel() // 4 // self.tile) * self.tile
        # One OpenMP team per contiguous region. Leave partial tiles to
        # PyTorch to preserve its tail rounding. Grad is a consumed mailbox.
        skip = 0
        if self.native and self.tile % 64 == 0:
            end = self.w.numel() // self.tile * self.tile
            hip = self.hip
            concurrent = (hip.running(grad, dest, scale, self.step.item(), self.lr)
                          if hip else nullcontext())
            with concurrent:
                regions = ((hip.n, end),) if hip else ((0, prefix), (prefix, end))
                for start, stop in regions:
                    if start == stop:
                        continue
                    region = slice(start, stop)
                    output = dest[region] if dest is not None and start >= prefix else None
                    self.native(self.w[region], self.m[region], self.v[region], grad[region],
                                output, scale, self.step.item(), self.lr,
                                count if fused else 1)
                    if stop == prefix:
                        radeon.dispatch(self.w, radeon.direct[3][0], prefix)
            skip = end // self.tile
        for i, ((w, m, v), g) in enumerate(zip(self.blocks, grad.split(self.tile))):
            if i < skip:
                continue
            if fused:
                g.div_(count)
            if scale is not None:
                g.mul_(scale)
            torch._fused_adamw_([w], [g], [m], [v], [], [self.step],
                                lr=self.lr, beta1=.9, beta2=.999, weight_decay=.01,
                                eps=1e-8, amsgrad=False, maximize=False)
            if dest is not None:
                start = i * self.tile
                if start >= prefix:
                    dest[start:start+w.numel()].copy_(w)
                elif start + w.numel() == prefix:
                    radeon.dispatch(self.w, radeon.direct[3][0], prefix)
        if prefix:
            radeon.finish()
            dest[:prefix].copy_(radeon.direct[3][0][:prefix])
