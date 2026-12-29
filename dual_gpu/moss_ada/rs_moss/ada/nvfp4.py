"""Experimental SM120 frozen dX. E2M1 pairs, E4M3 per 16, FP32 tensor scale."""
import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from .gb206_accel import _Packed


@triton.jit
def _pack(X, V, S, A, BAD, Z, Gate, M, factor, n, K: tl.constexpr, B: tl.constexpr):
    pid = tl.program_id(0)
    row = pid // (K//64)*B + tl.arange(0, B)
    start = pid % (K//64)*64
    x = tl.load(X + row[:, None]*K + start + tl.arange(0,64)[None,:],
                row[:,None] < n, 0.).to(tl.float32)
    if Gate is not None:
        gate = tl.load(Gate + start + tl.arange(0,64)).to(tl.float32)
        x = tl.where(row[:,None] < n, (x * gate[None,:]).to(tl.bfloat16).to(tl.float32), 0.)
    if Z is not None:
        tl.store(Z + row[:, None]*K + start + tl.arange(0,64)[None,:],
                 x * factor, row[:,None] < n)
    a = tl.load(A)
    if (a.to(tl.int32, bitcast=True) & 0x7fffffff) >= 0x7f800000:
        tl.atomic_or(BAD, 1)
    x = tl.reshape(x, (B,4,16)) / a
    peak = tl.max(tl.abs(x), 2) / 6.
    if M is not None:
        # Optional per-block scale choice. The values below are packed with the stored scale either way.
        peak = peak * tl.load(M + row[:, None]*(K//16) + start//16 + tl.arange(0,4)[None,:], row[:,None] < n, 1.)
    s = tl.clamp(peak, 0.001953125, 448.).to(tl.float8e4nv)
    q = tl.reshape(x / s.to(tl.float32)[:,:,None], (B,32,2))
    lo, hi = tl.split(q)
    pairs = tl.inline_asm_elementwise(
        "{ .reg .b8 p; cvt.rn.satfinite.e2m1x2.f32 p, $2, $1; mov.b32 $0, {p,0,0,0}; }",
        constraints="=r,f,f", args=[lo, hi], dtype=tl.int32, is_pure=True, pack=1)
    tl.store(V + row[:,None]*(K//2) + start//2 + tl.arange(0,32)[None,:], pairs)
    base = row//128*(K//64)*512 + row%32*16 + row//32%4*4
    tl.store(S + base[:,None] + start//64*512 + tl.arange(0,4)[None,:], s)


def view(buf, offset, n, k):
    v = buf[offset:offset+n*k//2].view(torch.float4_e2m1fn_x2).view(n,k//2)
    offset += n*k//2
    return _Packed(v, buf[offset:offset+n*k//16].view(torch.float8_e4m3fn))


_GRID = (0., .5, 1., 1.5, 2., 3., 4., 6.)
FACTORS = tuple(.5 + i/40 for i in range(33))  # 0.5 ... 1.3 times the block maximum / 6


def _e2m1(x):
    grid = torch.tensor(_GRID, device=x.device)
    return grid[torch.bucketize(x.abs().clamp(max=6.), (grid[1:]+grid[:-1])/2)].copysign(x)


def multipliers(x, a, rows=256):
    """Per 16-value block, the scale factor with the lowest emulated squared error.

    After CHALICE (arXiv 2612.04850), reduced to a search over legal E4M3 scales. 1.0 is kept
    unless another factor is strictly better. Returns (factors [n,k/16], error before, after)
    in units of the tensor scale. Only the choice depends on this emulation: _pack encodes.
    """
    n,k = x.shape
    out = torch.ones((n,k//16), device=x.device, dtype=torch.float32)
    before = after = 0.
    for i in range(0, n, rows):
        z = (x[i:i+rows].float() / a).view(-1, k//16, 16)
        peak = z.abs().amax(2) / 6.
        best = None
        for f in (1.,) + FACTORS:
            s = (peak*f).clamp(0.001953125, 448.).to(torch.float8_e4m3fn).float()[..., None]
            err = (_e2m1(z/s)*s - z).square().sum(2)
            if best is None:
                best = err
                before += float(err.sum())
            else:
                better = err < best
                best = torch.where(better, err, best)
                out[i:i+rows][better] = f
        after += float(best.sum())
    return out, before, after


def encode(x, bad, *, peaks=None, factor=None, gate=None, search=None):
    n,k = x.shape
    if not (x.is_cuda and x.is_contiguous() and not x.is_neg() and x.dtype == torch.bfloat16
            and n and k and k%128 == 0 and n*k < 2**31 and bad.device == x.device
            and bad.dtype == torch.int32 and bad.numel()==1):
        raise ValueError('invalid NVFP4 panel')
    m = triton.cdiv(n,16)*16
    v = x.new_empty((m,k//2),dtype=torch.uint8)
    s = x.new_empty((triton.cdiv(n,128)*128*k//16,),dtype=torch.float8_e4m3fn)
    if gate is not None:
        # Preserve the original BF16 rounding without materializing g * gate.
        from .ada_fp8 import _maximum
        if (peaks is not None or gate.shape != (1,k) or gate.device != x.device
                or gate.dtype != x.dtype or gate.is_neg() or not gate.is_contiguous()):
            raise ValueError('invalid NVFP4 gate')
        count = triton.cdiv(x.numel(), 4096)
        partial = x.new_empty((count,), dtype=torch.int32)
        _maximum[(count,)](x, gate, partial, x.numel(), k, 4096)
        maximum = partial.amax().view(torch.float32)
    elif peaks is None:
        maximum = torch.linalg.vector_norm(x, float('inf'), dtype=torch.float32)
    else:
        if (not ((k == 16384 and peaks.shape == (triton.cdiv(n,32)*128,)) or (k == 8192 and peaks.shape == (triton.cdiv(n,64)*64,)))
                or peaks.device != x.device or peaks.dtype != torch.int32):
            raise ValueError('invalid NVFP4 SiTU peaks')
        maximum = peaks.amax().view(torch.float32)
    a = maximum.reshape(1).clamp_min_(1.e-25).div_(2688.)
    z = torch.empty_like(x) if factor is not None and (factor != 1 or gate is not None) else None
    chosen = None
    if search is not None:
        # Start-up only, for frozen operands. The list receives the emulated error before and after.
        if gate is not None or factor is not None:
            raise ValueError('scale search is for frozen operands')
        chosen, before, after = multipliers(x, a)
        search.append((before, after))
    _pack[(m//16*(k//64),)](x,v,s,a,bad,z,gate,chosen,1. if factor is None else float(factor),n,k,16)
    packed = _Packed(v.view(torch.float4_e2m1fn_x2),s),a
    return packed if factor is None else (x if z is None else z, packed)


def product(a,b):
    x,ax = a
    w,aw = b
    r = [F.ScalingType.BlockWise1x16,F.ScalingType.TensorWise]
    sw = [F.SwizzleType.SWIZZLE_32_4_4,F.SwizzleType.NO_SWIZZLE]
    return F.scaled_mm(x.values,w.values.T,[x.scales,ax],r,[w.scales,aw],r,sw,sw,
                       output_dtype=torch.bfloat16,use_fast_accum=False)
