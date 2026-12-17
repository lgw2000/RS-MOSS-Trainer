"""Mixed-1K FFN: produce the LoRA residual and SiTU together.
On backward, materialize SiTU output for the adapter gradient while differentiating it.
"""

import torch
import triton
import triton.language as tl

from .ffn_epilogue import paired
from .matmul import mm
from .rank32 import expand


@triton.jit
def _bf(x):
    return x.to(tl.bfloat16).to(tl.float32)


@triton.jit
def _unpack(x, shift: tl.constexpr):
    return (x >> shift).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)


def pack_lut(table):
    if table.dtype != torch.bfloat16 or table.shape != (65536, 8) or not table.is_cuda:
        raise ValueError("expected MOSS BF16 SiTU table")
    # Reuse the original ATen BF16 values. For each gate, 1-s is recovered
    # with the same BF16 rounding as in the original table.
    with torch.no_grad(), torch.autocast("cuda", enabled=False):
        return (
            table[:, [0, 2]].contiguous().view(torch.int32),
            table[:, [1, 3, 4, 5]].contiguous().view(torch.int64),
        )


class FFN(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, w1, d1, u1, w2, d2, u2, skip, gate, forward_lut, packed, input_grad):
        ctx.input_grad = input_grad
        a = x[0]
        h1 = a @ d1.T
        pair, y = paired(a, w1, h1, u1, forward_lut, (128, 128, 64, 4, 2, 32))
        base = mm(y, w2)
        h2 = y @ d2.T
        htab, gtab = packed
        ctx.save_for_backward(x, w1, d1, u1, w2, d2, u2, gate, htab, h1, h2, pair, gtab)
        return expand(base, h2, u2, True, skip, gate).unsqueeze(0)

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, grad):
        x, w1, d1, u1, w2, d2, u2, gate, lut, h1, h2, pair, gtab = ctx.saved_tensors
        g = grad[0] * gate
        du2 = g.T @ h2
        dh2 = g @ u2
        from .tail_first import fused

        dg, dd2, du1 = fused(pair, mm(g, w2.T), dh2, d2, h1, lut, gtab, (32, 64, 4, 2, True))
        dh1 = dg @ u1
        dd1 = dh1.T @ x[0]
        dx = ctx.input_grad(dg, w1.T, dh1, d1)
        return dx.unsqueeze(0), None, dd1, du1, None, dd2, du2, grad, None, None, None, None


def bind(modulate):
    from library.moss_training_ops import _table

    from .ffn_input import CheckedInput

    tables = {}
    input_grad = CheckedInput()

    def call(b, x, modulation, *, hits):
        shift, scale, gate = modulation.unbind(1)[3:]
        y, x = modulate(b.norm2, x, scale, shift, hits)
        if not (
            y.is_cuda
            and y.requires_grad
            and y.is_contiguous()
            and x.is_contiguous()
            and x.dtype == y.dtype == gate.dtype == torch.bfloat16
            and x.shape == y.shape == (1, y.size(1), 3072)
            and gate.shape == (1, 3072)
            and not gate.requires_grad
            and gate.is_contiguous()
            and torch.is_autocast_enabled("cuda")
            and torch.get_autocast_dtype("cuda") == torch.bfloat16
        ):
            raise ValueError("unsupported FFN input")
        params = []
        for layer, n, k in ((b.proj.ffn_up_gate, 16384, 3072), (b.proj.ffn_down, 3072, 8192)):
            owner = layer.forward.args[1].args[1].__self__
            if not (
                owner.training
                and layer.training
                and not layer.weight.requires_grad
                and layer.weight.dtype == y.dtype
                and layer.weight.shape == (n, k)
                and owner.scale == owner.multiplier == 1
                and layer.bias is owner.dropout is owner.rank_dropout is owner.module_dropout is None
                and owner.lora_up.bias is owner.lora_down.bias is None
                and owner.lora_up.weight.shape == (n, 32)
                and owner.lora_down.weight.shape == (32, k)
                and all(
                    z.device == y.device and z.is_contiguous() and not z.is_neg()
                    for z in (layer.weight, owner.lora_down.weight, owner.lora_up.weight)
                )
            ):
                raise ValueError("unsupported FFN projection")
            params.extend(
                [layer.weight.T, owner.lora_down.weight.bfloat16(), owner.lora_up.weight.bfloat16()]
            )
        hits["fused_ffn"] += 1
        hits["tail_first_enabled"] += 1
        hits["ffn_paired"] += 1
        hits["ffn_compact"] += 1
        hits["packed_lut"] += 1
        if x.device not in tables:
            # Retain only the two columns used by forward. Backward uses the same
            # BF16 coefficients packed by bit pattern, never quantized values.
            lut = _table(x.device)
            tables[x.device] = (lut[:, :2].T.contiguous(), pack_lut(lut))
        input_grad.hits = hits
        return FFN.apply(y, *params, x, gate, *tables[x.device], input_grad)

    return call
