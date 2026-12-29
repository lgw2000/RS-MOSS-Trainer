"""Slow CPU check (about a minute) of the lossy lazy backward's kernels in Triton's interpreter.

    python -B check_lazy.py

The interpreter has no BF16 dot, FP32-to-BF16 rounding or inline assembly. The shims below
supply them. This checks addressing, selection and skipping, not NVIDIA code generation:
rs_moss.lazy.attach repeats the bitwise comparison on the training GPU.
"""
import os

os.environ["TRITON_INTERPRET"] = "1"  # read when triton is imported

from collections import Counter  # noqa: E402
import ctypes  # noqa: E402
from types import SimpleNamespace  # noqa: E402
import unittest  # noqa: E402
from unittest.mock import patch  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402
import triton.language as tl  # noqa: E402
from triton.runtime import interpreter as I  # noqa: E402

Handle, Builder = I.TensorHandle, type(I.interpreter_builder)

def f32(h):
    if h.dtype.scalar == tl.bfloat16:
        return (h.data.astype(np.uint32) << 16).view(np.float32)
    return h.data

def dot(self, a, b, d, *_):
    return Handle((np.matmul(f32(a), f32(b)) + d.data).astype(np.float32), d.dtype.scalar)

def cast(self, src, dst, *_):
    s, d = src.dtype.scalar, dst.scalar
    if s == tl.bfloat16 and d == tl.float32:
        return Handle(f32(src), d)
    if s == tl.float32 and d == tl.bfloat16:
        x = torch.from_numpy(np.ascontiguousarray(src.data)).to(torch.bfloat16)
        return Handle(x.view(torch.int16).numpy().view(np.uint16).reshape(src.data.shape), d)
    return Handle(src.data.astype(I._get_np_dtype(dst)), d)

def assembly(self, text, constraints, values, *_):
    assert text.startswith("add.rn.ftz.f32")
    return Handle(values[0].data + values[1].data, tl.float32)

Builder.create_dot, Builder.create_inline_asm = dot, assembly
Builder.cast_impl = Builder.create_fp_to_fp = cast
Handle.get_result = lambda self, i: self
np.seterr(all="ignore")

from rs_moss import lazy  # noqa: E402
from rs_moss.lazy import Options, select  # noqa: E402


class Kernels(unittest.TestCase):
    HEADS = 4

    def setUp(self):
        # The interpreter is slow. Visit four heads in two groups of two.
        from rs_moss import shared

        def heads(*a):
            return range(a[0], self.HEADS, a[2]) if len(a) == 3 and a[1] == 24 else range(*a)

        for target, name, value in ((lazy, "range", heads), (shared, "range", heads)):
            p = patch.object(target, name, value, create=True)
            p.start()
            self.addCleanup(p.stop)
        real = lazy.group_size
        p = patch.object(lazy, "group_size", lambda width, nr: min(2, real(width, nr)))
        p.start()
        self.addCleanup(p.stop)

    def inputs(self, n, seed=0):
        g = torch.Generator().manual_seed(seed)
        q, k, v, dy = [torch.randn((1, n, 24, 128), generator=g).bfloat16().transpose(1, 2) for _ in range(4)]
        s = q.float() @ k.float().mT * lazy.scale
        l = s.logsumexp(-1)
        out = ((s - l[..., None]).exp() @ v.float()).bfloat16()
        return q, k, v, dy, out, l

    def dot(self, dy, out, n):
        z = torch.full((24, (n + 127) // 128 * 128), float("nan"))
        z[:, :n] = (dy[0].float() * out[0].float()).sum(-1)
        return z

    def grads(self, n):
        return tuple(torch.full((1, n, 24, 128), float("nan"), dtype=torch.bfloat16).transpose(1, 2)
                     for _ in range(3))

    def dense(self, q, k, v, dy, out, l, n, splits, limit):
        from rs_moss.shared import both
        g = self.grads(n)
        both(q, k, v, dy, l, self.dot(dy, out, n), None, g, n, (n + 127) // 128 * 128,
             (1, 32, 32, 4, 2, 64, 4, 3, True), splits, limit)
        return g

    def lazy(self, q, k, v, dy, out, l, n, plan, splits, limit):
        g = self.grads(n)
        return lazy.backward(q, k, v, dy, l, self.dot(dy, out, n), g, n, (n + 127) // 128 * 128,
                             plan, splits, limit)

    def same(self, a, b):
        for x, y in zip(a, b, strict=True):
            x, y = x[:, :self.HEADS], y[:, :self.HEADS]
            self.assertTrue(torch.equal(x.view(torch.int16), y.view(torch.int16)))

    def test_all_blocks_equal_dense(self):
        for n, splits, limit in ((65, 2, 128), (257, 3, 128)):
            data = self.inputs(n)
            nt = (n + 63) // 64
            plan = lazy.Plan(np.tile(np.arange(nt - 1, -1, -1, dtype=np.int32), (24, 1)),
                             np.ones((24, nt), np.float32), np.full(24, nt, np.int32), 0)
            self.same(self.lazy(*data, n, plan, splits, limit), self.dense(*data, n, splits, limit))

    def test_selection_equals_dense_with_weighted_dy(self):
        # One pass with grouped heads, and stripes which carry dK and dV.
        for n, splits, limit in ((301, 3, 11264), (321, 2, 64)):
            data = list(self.inputs(n, n))
            nr = (n + 127) // 128 * 128
            score = lazy.energy(data[3], self.dot(data[3], data[4], n), n, nr).numpy()
            direct = [(data[3][0, :, i:i + 64].float() * 2.**40).square().sum((1, 2)) for i in range(0, n, 64)]
            np.testing.assert_allclose(score, torch.stack(direct, 1), rtol=1e-5)
            score[0], score[1, 0] = 0, 1e30
            for opt in (Options(keep=.5, rule="topk"), Options(keep=.5)):
                plan = select(score, n, opt)
                self.assertEqual(plan.counts[0], 0)
                self.assertEqual((plan.weights > 1).any(), opt.rule == "sample")
                reference = data[:3] + [lazy.weigh(data[3], plan)] + data[4:]
                self.same(self.lazy(*data, n, plan, splits, limit),
                          self.dense(*reference, n, splits, limit))

    def test_skipped_blocks_are_never_read(self):
        n = 257
        q, k, v, dy, out, l = self.inputs(n)
        score = np.random.RandomState(1).rand(24, 5).astype(np.float32)
        score[1, 1:] = 0  # fewer blocks than the other head in its group
        plan = select(score, n, Options(keep=.4, rule="topk"))
        self.assertEqual(plan.counts[:4].tolist(), [2, 1, 2, 2])
        z = self.dot(dy, out, n)
        nr = z.shape[1]
        want = lazy.backward(q, k, v, dy, l, z, self.grads(n), n, nr, plan, 2, 11264)
        for h in range(24):
            for b in plan.blocks[h, plan.counts[h]:]:
                s = slice(b * 64, b * 64 + 64)
                q[0, h, s] = dy[0, h, s] = z[h, s] = l[0, h, s] = float("nan")
        got = lazy.backward(q, k, v, dy, l, z, self.grads(n), n, nr, plan, 2, 11264)
        self.same(got, want)
        self.assertTrue(all(x[:, :self.HEADS].isfinite().all() for x in got))

    def test_runner_selects_or_returns_the_dense_result(self):
        n = 130
        data = self.inputs(n)

        def bwd(ptrs, strides, rows, scale, mode, stream):
            self.assertEqual((rows, mode), (n, 4))
            z = self.dot(data[3], data[4], n).contiguous()
            ctypes.memmove(ptrs[10], z.data_ptr(), z.nbytes)
            return 0

        kernel = SimpleNamespace(compatible=lambda *_: True, splits=3, mod=SimpleNamespace(bwd=bwd))
        hits = Counter()
        runner = lazy.Lazy(kernel, lambda *a: "dense", Options(keep=.5), hits)
        runner.verified.add((False, True))
        with patch.object(torch.cuda, "current_stream", return_value=SimpleNamespace(cuda_stream=0)):
            got = runner(*data)
            score = lazy.energy(data[3], self.dot(data[3], data[4], n), n, 256).numpy()
            plan = select(score, n, Options(keep=.5))
            self.same(got, self.lazy(*data, n, plan, 3, 11264))
            self.assertEqual((hits["lazy_bwd"], hits["lazy_blocks"], hits["lazy_kept"]),
                             (1, 72, plan.counts.sum()))
            data[3][0, 1, 129, 3] = float("nan")
            self.assertEqual(runner(*data), "dense")
            self.assertEqual(hits["lazy_nonfinite"], 1)
            data[3][0, 1, 129, 3] = 0
            runner.verified.clear()  # a kernel variant attach never compared
            self.assertEqual(runner(*data), "dense")
            self.assertEqual((hits["lazy_unverified"], hits["lazy_bwd"]), (1, 1))

    def attach(self, n, stripe, opt=Options(keep=.5), damage=None, boom=None):
        """Run attach on real kernels. The CUDA launch, timing and head count are replaced."""
        from rs_moss import preflight
        data = self.inputs(n)
        ref = self.dense(*data, n, 2, 256)
        dot, energy = self.dot, lazy.energy
        if damage == "gradient":
            ref[2][0, 1, 3, 5] = 7

        def bwd(ptrs, *_):
            z = dot(data[3], data[4], n).contiguous()
            ctypes.memmove(ptrs[10], z.data_ptr(), z.nbytes)
            return 0

        def scores(*a):
            e = energy(*a)
            if damage == "score":
                e[2, 1] *= 1.01
            return e.nan_to_num(1) if damage == "nan" else e

        def check(actual, expected, rows):
            for x, y in zip(actual, expected, strict=True):
                if not torch.equal(x[:, :self.HEADS].view(torch.int16), y[:, :self.HEADS].view(torch.int16)):
                    raise preflight.Unsupported("bit mismatch")

        def dense(q, k, v, dy, o, l, mode=3):
            return self.dense(q, k, v, dy, o, l, n, 2, 256)

        def probe(kernel, rows, measure, compare_variants):
            if boom:
                raise boom
            return compare_variants(data, ref)

        kernel = SimpleNamespace(compatible=lambda *_: True, splits=2, device=None, mod=SimpleNamespace(bwd=bwd))
        hits = Counter()
        with (patch.object(torch.cuda, "current_stream", return_value=SimpleNamespace(cuda_stream=0)),
              patch.object(lazy, "measure", return_value=(9., 5., 8., .9)),
              patch("builtins.print"), patch.object(lazy, "energy", scores),
              patch.object(lazy, "shared_width", return_value=stripe),
              patch.object(preflight, "check_gradients", check), patch.object(preflight, "probe", probe)):
            runner = lazy.attach(kernel, dense, n, opt, hits)
        return runner, dense, hits

    def test_attach_verifies_every_reachable_variant(self):
        for stripe, variants in ((256, {(False, False), (False, True)}),
                                 (64, {(False, False), (False, True), (True, False), (True, True)})):
            runner, dense, hits = self.attach(130, stripe)
            self.assertIsNot(runner, dense)
            self.assertEqual(runner.verified, variants)
            self.assertEqual((hits["lazy_exact_ms_130"], hits["lazy_break_even_130"]), (9, .9))
            self.assertNotIn("lazy_bwd", hits)

    def test_attach_failures_keep_the_exact_runner(self):
        for kw in (dict(damage="gradient"), dict(damage="score"), dict(damage="nan"),
                   dict(boom=torch.cuda.OutOfMemoryError("x"))):
            runner, dense, hits = self.attach(130, 256, **kw)
            self.assertIs(runner, dense)
            self.assertIn("lazy_rejected_130", hits)

    def test_nonfinite_and_underflow_reach_the_dense_kernel(self):
        n = 130
        q, k, v, dy, out, l = self.inputs(n)
        for value in (float("nan"), float("inf"), 1e-36, 1e30):
            bad = dy.clone()
            bad[0, 3, 64:128] = 0
            bad[0, 3, 70, 5] = value
            self.assertIsNone(select(lazy.energy(bad, self.dot(bad, out, n), n, 256).numpy(), n, Options(keep=.5)))
        broken = out.clone()
        broken[0, 2, 129, 0] = float("nan")
        self.assertIsNone(select(lazy.energy(dy, self.dot(dy * 0, broken, n), n, 256).numpy(), n, Options(keep=.5)))


if __name__ == "__main__":
    unittest.main()
