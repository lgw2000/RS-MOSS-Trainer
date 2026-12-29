"""CPU checks for the optional NVFP4 dX scale search. The kernel runs in Triton's interpreter."""
import os
import subprocess
import sys

import numpy as np
import pytest
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
KERNEL = os.environ.get("TRITON_INTERPRET") == "1"
sys.path.insert(0, HERE)


def weight(n=128, k=256):
    g = torch.Generator().manual_seed(n + k)
    w = torch.randn((n, k), generator=g) * torch.exp(.5 * torch.randn((n, 1), generator=g)) * .02
    return w.bfloat16()


def scale(x):
    return x.abs().amax().float().clamp_min(1e-25) / 2688.


def test_search_never_raises_the_emulated_error_and_helps_on_random_weights():
    from rs_moss.ada import nvfp4
    x = weight()
    a = scale(x)
    chosen, before, after = nvfp4.multipliers(x, a, rows=48)
    assert chosen.shape == (128, 16) and set(chosen.unique().tolist()) <= set(torch.tensor((1.0, *nvfp4.FACTORS)).tolist())
    z = (x.float() / a).view(128, 16, 16)
    peak = z.abs().amax(2) / 6

    def error(f):
        s = (peak * f).clamp(0.001953125, 448.).to(torch.float8_e4m3fn).float()[..., None]
        return (nvfp4._e2m1(z / s) * s - z).square().sum(2)

    base, tuned = error(1.), error(chosen)
    assert (tuned <= base).all() and ((chosen == 1) | (tuned < base)).all()
    np.testing.assert_allclose((float(base.sum()), float(tuned.sum())), (before, after), rtol=1e-5)
    assert after < .9 * before
    # No factor in the list beats the chosen one.
    assert (tuned <= torch.stack([error(f) for f in nvfp4.FACTORS]).amin(0)).all()


def test_zero_and_saturated_blocks_keep_a_legal_scale():
    from rs_moss.ada import nvfp4
    x = weight()
    x[:4] = 0
    x[5, :16] = 0
    x[5, 3] = 1e-30  # far below the smallest scale
    chosen, before, after = nvfp4.multipliers(x, scale(x))
    assert (chosen[:4] == 1).all() and torch.isfinite(chosen).all() and after <= before


@pytest.mark.skipif(KERNEL, reason="parent process only")
def test_kernel_in_the_interpreter():
    run = subprocess.run([sys.executable, "-B", "-m", "pytest", "-q", "-p", "no:cacheprovider", __file__],
                         cwd=HERE, env={**os.environ, "TRITON_INTERPRET": "1"}, capture_output=True, text=True)
    assert run.returncode == 0, run.stdout[-3000:] + run.stderr[-3000:]


@pytest.mark.skipif(not KERNEL, reason="runs in a child process with TRITON_INTERPRET=1")
def test_pack_stores_the_chosen_scale_for_every_block():
    import triton.language as tl
    from triton.runtime import interpreter as I
    from rs_moss.ada import nvfp4

    Handle, Builder = I.TensorHandle, type(I.interpreter_builder)
    cast = Builder.cast_impl

    def e4m3(self, src, dst, *rest):
        # The interpreter has no FP8. Keep the rounded value in a float32 handle.
        if dst.scalar == tl.float8e4nv:
            v = torch.from_numpy(np.ascontiguousarray(src.data)).to(torch.float8_e4m3fn).float().numpy()
            return Handle(v, tl.float32)
        return cast(self, src, dst)

    def pairs(self, text, constraints, values, *_):
        assert "e2m1x2" in text
        lo, hi = (nvfp4._e2m1(torch.from_numpy(np.ascontiguousarray(v.data))).abs().numpy() for v in values)
        return Handle((lo * 2 + hi * 2 * 16).astype(np.int32), tl.int32)  # test encoding: two magnitudes

    Builder.cast_impl = Builder.create_fp_to_fp = e4m3
    Builder.create_inline_asm = pairs
    Handle.get_result = lambda self, i: self
    n, k = 40, 128
    x = weight(n, k)
    a = scale(x).reshape(1)
    chosen, _, _ = nvfp4.multipliers(x, a)
    assert (chosen != 1).any()
    m = 48

    def run(M):
        v = torch.zeros((m, k // 2), dtype=torch.int32)
        s = torch.full((128 * k // 16,), -1.)
        bad = torch.zeros(1, dtype=torch.int32)
        nvfp4._pack[(m // 16 * (k // 64),)](x, v, s, a, bad, None, None, M, 1., n, k, 16)
        assert not bad.item()
        return v, s

    plain, ones, tuned = run(None), run(torch.ones_like(chosen)), run(chosen)
    assert all(torch.equal(p, o) for p, o in zip(plain, ones, strict=True))
    z = (x.float() / a).view(n, k // 16, 16)
    want = (z.abs().amax(2) / 6 * chosen).clamp(0.001953125, 448.).to(torch.float8_e4m3fn).float()
    rows = torch.arange(n)
    for block in range(k // 16):
        # The swizzled position _pack writes, for 128-row by 64-column tiles.
        at = rows // 128 * (k // 64) * 512 + rows % 32 * 16 + rows // 32 % 4 * 4 + block // 4 * 512 + block % 4
        assert torch.equal(tuned[1][at], want[:, block]), block
        codes = tuned[0][:n, block * 8:block * 8 + 8]
        decoded = torch.stack((codes % 16 / 2., codes // 16 / 2.), 2).view(n, 16)
        assert torch.equal(decoded, nvfp4._e2m1(z[:, block] / want[:, block, None]).abs()), block
