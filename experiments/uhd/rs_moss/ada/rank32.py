"""MOSS single-pass experiment. BF16 rounding *before* each addition is intentional."""

import torch
import triton
import triton.language as tl

from .matmul import mm


@triton.jit
def _expand_add(
    A,
    W,
    BASE,
    OUT,
    SKIP,
    GATE,
    m,
    N: tl.constexpr,
    TRANS: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
):
    i = tl.program_id(0) * BM + tl.arange(0, BM)
    j = tl.program_id(1) * BN + tl.arange(0, BN)
    k = tl.arange(0, 32)
    ix = i[:, None] * N + j[None, :]
    acc = tl.load(BASE + ix, i[:, None] < m, other=0.0)
    a = tl.load(A + i[:, None] * 32 + k[None, :], i[:, None] < m, other=0.0)
    if TRANS:
        b = tl.load(W + j[:, None] * 32 + k[None, :])
        delta = tl.dot(a, tl.trans(b))
    else:
        b = tl.load(W + k[:, None] * N + j[None, :])
        delta = tl.dot(a, b)
    v = (acc.to(tl.float32) + delta.to(tl.bfloat16).to(tl.float32)).to(tl.bfloat16)
    if GATE is not None:
        skip = tl.load(SKIP + ix, i[:, None] < m, other=0.0)
        g = tl.load(GATE + j)
        h = (v.to(tl.float32) * g[None, :].to(tl.float32)).to(tl.bfloat16)
        v = (skip.to(tl.float32) + h.to(tl.float32)).to(tl.bfloat16)
    tl.store(OUT + ix, v, i[:, None] < m)


def expand(base, a, w, trans, skip=None, gate=None, tile=(64, 128, 4)):
    m, n = base.shape
    bm, bn, nw = tile
    if not (
        n % bn == 0
        and a.shape == (m, 32)
        and w.shape == ((n, 32) if trans else (32, n))
        and all(
            z.is_contiguous()
            and z.dtype == torch.bfloat16
            and z.device == base.device
            and not z.is_neg()
            for z in (base, a, w, skip, gate)
            if z is not None
        )
    ):
        raise ValueError("unsupported rank-32 projection")
    if gate is not None and (gate.shape != (1, n) or skip.shape != (1, m, n) or gate.requires_grad):
        raise ValueError("expected frozen gate")
    _expand_add[(triton.cdiv(m, bm), n // bn)](
        a, w, base, base, skip, gate, m, n, trans, bm, bn, num_warps=nw, enable_fp_fusion=False
    )
    return base


class Linear(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, wt, d, u, skip, gate, second):
        ctx.shared = second is not None
        a = x.flatten(0, 1)
        ctx.fused = gate is not None and wt.shape == (3072, 3072) and not ctx.shared
        if ctx.fused:
            from .skin_epilogue import square

            h = a @ d.T
            y = square(a, wt, h, u, True, skip, gate)
        else:
            y = mm(a, wt)
            h = a @ d.T
            y = expand(y, h, u, True, skip, gate)
        ctx.save_for_backward(x, wt, d, u, h, gate)
        return y.unsqueeze(0)

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, dy):
        x, wt, d, u, h, gate = ctx.saved_tensors
        g = dy.flatten(0, 1).contiguous()
        if gate is not None:
            g = g * gate
        a = x.flatten(0, 1)
        du = g.T @ h
        dh = g @ u
        dd = dh.T @ a
        if ctx.shared:
            # V -> K -> Q. Deposit the two contributions separately into autograd's
            # accumulator for K and Q (LoRA first, then the frozen base).
            return (dh @ d).unsqueeze(0), None, dd, du, None, None, (mm(g, wt.T)).unsqueeze(0)
        if ctx.fused:
            from .skin_epilogue import square

            dx = square(g, wt.T, dh, d, False)
        else:
            dx = expand(mm(g, wt.T), dh, d, False)
        return dx.unsqueeze(0), None, dd, du, dy if gate is not None else None, None, None


def install(layer, original, x, residual_pair=None, *, hits, shared=False):
    owner = original.args[1].__self__
    if not (
        x.ndim == 3
        and x.shape[0] == 1
        and x.is_contiguous()
        and x.is_cuda
        and x.requires_grad
        and x.dtype == layer.weight.dtype == torch.bfloat16
        and not layer.weight.requires_grad
        and owner.scale == owner.multiplier == 1
        and owner.training
        and layer.training
        and layer.bias is owner.dropout is owner.module_dropout is owner.rank_dropout is None
        and owner.lora_down.bias is owner.lora_up.bias is None
        and owner.lora_down.out_features == 32
        and torch.is_autocast_enabled("cuda")
        and torch.get_autocast_dtype("cuda") == torch.bfloat16
    ):
        raise ValueError(("unsupported MOSS LoRA", x.shape, x.stride(), x.dtype, x.requires_grad))
    hits["rank32"] += 1
    skip, gate = (None, None) if residual_pair is None else residual_pair
    if gate is not None and layer.weight.shape == (3072, 3072) and not shared:
        hits["square_out"] += 1
    return Linear.apply(
        x,
        layer.weight.T,
        owner.lora_down.weight.bfloat16(),
        owner.lora_up.weight.bfloat16(),
        skip,
        gate,
        x if shared else None,
    )
