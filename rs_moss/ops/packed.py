"""Packed backward for the two halves of MOSS Image Base SiTU. Keeps all BF16 boundaries."""
import torch
from . import fused_norm, epilogue
import triton
import triton.language as tl
from library import moss_image_models as mm, moss_training_ops as ops

@triton.jit
def _bf(x):
    # Stop fusion across every PyTorch BF16 tensor boundary.
    return x.to(tl.bfloat16).to(tl.float32)


@triton.jit
def _pair(H, G, LUT, Y, DY, DH, DG, N, STRIPE: tl.constexpr, BACKWARD: tl.constexpr, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = i < N
    j = i + (i // STRIPE) * STRIPE if STRIPE > 0 else i
    h = tl.load(H + j, m, 0.).to(tl.uint16, bitcast=True).to(tl.int32) * 8
    g = tl.load(G + j, m, 0.).to(tl.uint16, bitcast=True).to(tl.int32) * 8
    b = tl.load(LUT + h).to(tl.float32)
    c = tl.load(LUT + g + 1).to(tl.float32)
    if BACKWARD:
        dy = tl.load(DY + i, m, 0.).to(tl.float32)
        h_prime = tl.load(LUT + h + 2).to(tl.float32)
        g_prime = tl.load(LUT + g + 3).to(tl.float32)
        a = tl.load(LUT + g + 4).to(tl.float32)
        s = tl.load(LUT + g + 5).to(tl.float32)
        s_inv = tl.load(LUT + g + 6).to(tl.float32)
        db = _bf(dy * c)
        dc = _bf(dy * b)
        # ATen sigmoid_backward uses (dy * (1 - sigmoid)) * sigmoid.
        ds = _bf(_bf(_bf(dc * a) * s_inv) * s)
        dt = _bf(_bf(_bf(_bf(dc * s) * 4.) * g_prime) * 0.25)
        tl.store(DH + j, _bf(_bf(db * 25.) * h_prime) * 0.04, m)
        tl.store(DG + j, ds + dt, m)
    else:
        tl.store(Y + i, b * c, m)



class Packed(torch.autograd.Function):
    @staticmethod
    def forward(ctx,x):
        ctx.save_for_backward(x)
        h,g=x.chunk(2,-1)
        return ops.situ(h,g)

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx,dy):
        x,=ctx.saved_tensors
        h,g=x.chunk(2,-1)
        n=h.numel()
        out=torch.empty_like(x)
        dh,dg=out.chunk(2,-1)
        with torch.cuda.device(x.device):
            _pair[(triton.cdiv(n,512),)](h,g,ops._table(x.device),None,dy.resolve_neg().contiguous(),dh,dg,
                                          n,h.size(-1),True,512,enable_fp_fusion=False)
        return out

def activation(pair,boost,hits=None):
    if (boost and pair.dtype==torch.bfloat16 and pair.is_cuda and pair.is_contiguous()
            and not pair.is_neg() and pair.ndim==3 and pair.shape[-1]==16384 and 0<pair.numel()<2**30):
        if hits is not None:
            hits['packed'] += 1
        return Packed.apply(pair)
    return mm.situ_glu(*pair.chunk(2,-1),boost)

def block_forward(b,x,rope,modulation,attn_params,*,hits=None):
    boost=b.moss_boost and b.training and torch.is_grad_enabled()
    shift_a, scale_a, gate_a, shift_f, scale_f, gate_f = modulation.unbind(1)
    y = fused_norm.modulate(b.norm1, x, scale_a, shift_a, hits)
    dtype = b.norm1.weight.dtype
    y = y.to(dtype)
    q = fused_norm.rotary(b.q_norm, b.proj.q(y).unflatten(-1, (b.heads, -1)), rope, hits)
    k = fused_norm.rotary(b.k_norm, b.proj.k(y).unflatten(-1, (b.heads, -1)), rope, hits)
    v = b.proj.v(y).unflatten(-1, (b.heads, -1))
    del y
    attn = mm.attention([q.to(v.dtype), k.to(v.dtype), v], attn_params=attn_params)
    del q, k, v
    x = project(b.proj.o, attn, x, gate_a, hits)
    del attn
    y = fused_norm.modulate(b.norm2, x, scale_f, shift_f, hits)
    h = b.proj.ffn_up_gate(y.to(dtype))
    del y
    return project(b.proj.ffn_down, activation(h, boost, hits), x, gate_f, hits)

def project(layer, y, x, gate, hits):
    if (getattr(layer.forward, 'rs_epilogue', False) and not layer._forward_hooks
            and not layer._forward_pre_hooks and not layer._backward_hooks):
        return layer(y, residual_pair=(x,gate))
    return epilogue.residual(x, layer(y), gate, hits)
