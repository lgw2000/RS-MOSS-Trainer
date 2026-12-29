"""Fast CPU checks for the lossy lazy backward. check_lazy.py runs its kernels."""
from collections import Counter
import os
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from rs_moss import lazy
from rs_moss.lazy import Options, select
from rs_moss.policy import shared_width


class Selection(unittest.TestCase):
    def setUp(self):
        self.e = np.random.RandomState(3).lognormal(0, 3, (24, 507)).astype(np.float32)

    def test_off_by_default(self):
        self.assertIsNone(lazy.options({}))
        with patch("builtins.print") as said:
            self.assertIsNone(lazy.options({"MOSS_LAZY_KEEP": "1", "MOSS_LAZY_TAIL": "64"}))
        said.assert_called_once()
        self.assertEqual(lazy.options({"MOSS_LAZY_BUDGET": ".1"}), Options(budget=.1))
        for bad in ({"MOSS_LAZY_KEEP": "0"}, {"MOSS_LAZY_KEEP": "nan"}, {"MOSS_LAZY_BUDGET": "1"},
                    {"MOSS_LAZY_KEEP": ".5", "MOSS_LAZY_BUDGET": ".1"},
                    {"MOSS_LAZY_KEPT": ".5"}, {"MOSS_LAZY_RULE": "topk"}, {"MOSS_LAZY_TAIL": "-1"}):
            with self.assertRaises(ValueError):
                lazy.options(bad)

    def test_ties_prefer_lower_index_and_order_descends(self):
        p = select(np.ones((24, 9), np.float32), 9 * 64, Options(keep=.5, rule="topk"))
        self.assertEqual(p.counts.tolist(), [5] * 24)
        self.assertEqual(p.blocks[0, :5].tolist(), [4, 3, 2, 1, 0])
        p = select(np.ones((24, 9), np.float32), 9 * 64 - 40, Options(keep=.5, rule="topk", tail=30))
        self.assertEqual(p.blocks[7, :5].tolist(), [8, 7, 2, 1, 0])

    def test_nonfinite_is_not_ranked(self):
        for bad in (np.nan, np.inf):
            self.e[5, 6] = bad
            for rule in ("sample", "topk"):
                self.assertIsNone(select(self.e, 507 * 64, Options(keep=.1, rule=rule)))

    def test_zero_blocks_are_free(self):
        self.e[:, 10:] = 0
        for rule in ("sample", "topk"):
            p = select(self.e, 507 * 64, Options(keep=.5, rule=rule))
            self.assertEqual((p.counts == 10).all(), True)
            self.assertEqual((p.weights.max(), p.dropped), (1, 0))
        self.assertEqual(select(self.e * 0, 507 * 64, Options(keep=.5)).counts.sum(), 0)

    def test_extreme_scores_stay_on_target(self):
        e = np.full((24, 100), 1e30, np.float32)
        e[:, 0] = 1e-37
        q = lazy._probabilities(np.sqrt(e.astype(np.float64)), np.full(24, 50))
        self.assertTrue((q.sum(1) <= 50).all() and (q.sum(1) > 24).all())

    def test_probe_plans_cover_what_training_can_select(self):
        rs = np.random.RandomState(0)
        for n in (4111, 11300, 16399, 32414):
            limit = shared_width(n, 3)
            checked = {lazy.variant(p, limit) for p in [lazy.full_plan(n), *lazy.probe_plans(n, limit)]}
            for opt in (Options(keep=.1), Options(keep=.35), Options(keep=.75), Options(budget=.1), Options(budget=.01)):
                for spread in (.1, 1.5, 4):
                    e = np.exp(rs.randn(24, (n + 63) // 64) * spread).astype(np.float32)
                    self.assertIn(lazy.variant(select(e, n, opt), limit), checked, (n, opt, spread))

    def test_budget_is_maximal(self):
        p = select(self.e, 507 * 64, Options(budget=.1, rule="topk"))
        for h, row in enumerate(self.e.astype(np.float64)):
            kept = np.zeros(507, bool)
            kept[p.blocks[h, :p.counts[h]]] = True
            lost = row[~kept].sum()
            self.assertLessEqual(lost, .1 * row.sum())
            self.assertGreater(lost + row[kept].min(), .1 * row.sum())

    def test_sampling_is_repeatable_unbiased_and_on_target(self):
        opt = Options(keep=.3)
        a, b = (select(self.e, 507 * 64, opt) for _ in range(2))
        self.assertTrue(all((getattr(a, k) == getattr(b, k)).all() for k in ("blocks", "weights", "counts")))
        self.assertTrue((np.frexp(a.weights[a.weights > 0])[0] == .5).all())
        q = lazy._probabilities(np.sqrt(self.e.astype(np.float64)), np.full(24, 153))
        self.assertTrue((q.sum(1) <= 153).all() and (q.sum(1) > 140).all())
        hits = sum((lazy._uniform(bytes([i & 255, i >> 8]), q.shape) < q) for i in range(4000))
        error = (hits / 4000 - q) / np.sqrt(np.maximum(q * (1 - q), 1e-9) / 4000)
        self.assertLess(abs(error[q < 1].mean()), .05)
        self.assertLess(abs(error[q < 1].std() - 1), .05)


class Hook(unittest.TestCase):
    def test_running_out_of_memory_in_the_check_keeps_the_exact_runner(self):
        import torch
        from rs_moss import preflight
        hits = Counter()
        with (patch.object(preflight, "probe", side_effect=torch.cuda.OutOfMemoryError("x")),
              patch("builtins.print")):
            self.assertEqual(lazy.attach(SimpleNamespace(splits=3), "exact", 32414, Options(keep=.5), hits), "exact")
        self.assertIn("lazy_rejected_32414", hits)

    def test_break_even_counts_the_whole_call(self):
        now = [0.]

        def call(self, *inputs, plan=None):
            now[0] += .002 + .010 * self.opt.keep  # seconds: fixed cost plus the kept share

        def exact(*inputs):
            now[0] += .007

        import torch
        runner = lazy.Lazy(SimpleNamespace(device=None), exact, Options(keep=.6), Counter())
        with (patch.object(torch.cuda, "synchronize"), patch.object(lazy, "perf_counter", lambda: now[0]),
              patch.object(lazy.Lazy, "__call__", call)):
            np.testing.assert_allclose(lazy.measure(runner, (), 0), (7, 4.5, 9.5, .5))
        self.assertEqual(runner.hits, {})

    def runs(self, env):
        """Drive training.make_sdpa up to the autograd node. Return the attach calls."""
        import torch
        from rs_moss import training
        device = torch.device("cuda", 0)
        kernel = SimpleNamespace(device=device, valid_operand=lambda *_: True)
        q = SimpleNamespace(device=device, ndim=4, is_cuda=True, shape=(1, 24, 32414, 128),
                            size=lambda i: (1, 24, 32414, 128)[i])
        clean = {k: v for k, v in os.environ.items() if not k.startswith("MOSS_")}
        hits = Counter()
        flash = torch.nn.attention.SDPBackend.FLASH_ATTENTION.value
        with (patch.dict(os.environ, {**clean, **env}, clear=True),
              patch.object(training, "select", return_value=kernel),
              patch.object(training, "qualify", return_value="exact") as qualify,
              patch.object(lazy, "attach", return_value="lossy") as attach,
              patch.object(torch, "are_deterministic_algorithms_enabled", return_value=True),
              patch.object(torch, "_fused_sdp_choice", return_value=flash),
              patch.object(torch.autograd.Function, "apply", return_value="split", create=True),
              patch.object(torch.cuda, "mem_get_info", return_value=(2**34, 2**34)),
              patch.object(torch.cuda, "memory_allocated", return_value=0),
              patch.object(torch.cuda, "memory_reserved", return_value=0),
              patch.object(torch.cuda, "get_per_process_memory_fraction", return_value=1.0),
              patch("builtins.print")):
            self.assertEqual(training.make_sdpa(hits)(q, q, q), "split")
            self.assertEqual(qualify.call_count, 1)
        return attach.call_args_list, hits

    def test_only_an_explicit_request_wraps_the_exact_runner(self):
        for env in ({}, {"MOSS_LAZY_KEEP": "1.0"}):
            calls, hits = self.runs(env)
            self.assertEqual(calls, [])
            self.assertNotIn("lossy_requested", hits)
        calls, hits = self.runs({"MOSS_LAZY_KEEP": "0.5"})
        self.assertEqual(calls[0].args[1:4], ("exact", 32414, Options(keep=.5)))
        self.assertIn("keep=0.5", hits["lossy_requested"])


if __name__ == "__main__":
    unittest.main()
