"""Exercise the per-shape decision rules without a CUDA device or a model."""
from collections import Counter
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from rs_moss import routing
from rs_moss.preflight import check_gradients
from rs_moss.policy import Unsupported


class RoutingTests(unittest.TestCase):
    def setUp(self):
        self.base = SimpleNamespace(splits=2, config=None, stripe=0)
        self.hits = Counter()
        self.choices = {}

    def select(self, rows, mode="auto"):
        return routing.qualify(self.base, rows, mode, self.choices, self.hits)

    def test_gradient_check_distinguishes_signed_zero(self):
        zero = torch.zeros(1, dtype=torch.bfloat16)
        for i, key in enumerate(("dQ", "dK", "dV")):
            values = [zero] * 3
            values[i] = -zero
            with self.assertRaisesRegex(Unsupported, key):
                check_gradients(values, (zero, zero, zero), 1)

    def test_adjacent_lengths_only_share_preference(self):
        def probe(kernel, n, measure, *, compare_variants=None):
            if compare_variants:
                return "shared", routing.variant(kernel, n, "shared")
            if kernel.stripe:
                raise Unsupported("bit mismatch in dQ")

        with patch.object(routing, "probe", side_effect=probe) as run:
            first = self.select(32414)
            second = self.select(32415)
            third = self.select(32513)
        self.assertEqual([call.args[1] for call in run.call_args_list],
                         [32414, 32415, 32415, 32513])
        self.assertEqual((first.stripe, second.stripe, third.stripe), (11264, 0, 11264))
        self.assertEqual(self.hits["selected_32415"], "base")
        self.assertEqual(self.base.stripe, 0)
        self.assertIsNone(self.base.config)

    def test_fixed_path_requires_successful_fallback(self):
        with patch.object(routing, "probe", side_effect=Unsupported("bad output")) as run:
            with self.assertRaises(Unsupported):
                self.select(32414, "wide")
        self.assertEqual(run.call_count, 2)
        self.assertNotIn("selected_32414", self.hits)

    def test_failed_candidate_excluded_even_after_fast_first_timing(self):
        calls = Counter()

        def trial(kernel, inputs, ref, events):
            key = "shared" if kernel.stripe else ("wide" if kernel.config else "base")
            calls[key] += 1
            if key == "shared" and calls[key] == 3:
                raise Unsupported("bit mismatch")
            return {"base": 90, "wide": 80, "shared": 10}[key]

        with patch.object(routing.torch.cuda, "Event"), patch.object(routing, "_trial", trial):
            name, kernel = routing.tune(self.base, 32414, self.hits, (), ())
        self.assertEqual(name, "wide")
        self.assertEqual(kernel.config, (128, 8, 2))
        self.assertNotIn("median_ms_shared_32414", self.hits)

    def test_all_oom_is_retryable(self):
        with patch.object(routing.torch.cuda, "Event"), patch.object(
                routing, "_trial", side_effect=torch.cuda.OutOfMemoryError):
            with self.assertRaises(torch.cuda.OutOfMemoryError):
                routing.tune(self.base, 32414, self.hits, (), ())

    def test_rejected_path_not_used_when_other_candidates_fit(self):
        def trial(kernel, inputs, ref, events):
            if kernel.stripe:
                raise torch.cuda.OutOfMemoryError("not enough space for stripes")
            return 60 if kernel.config else 90

        with patch.object(routing.torch.cuda, "Event"), patch.object(routing, "_trial", trial):
            name, runner = routing.tune(self.base, 32414, self.hits, (), ())
        self.assertEqual((name, runner.stripe), ("wide", 0))
        self.assertIn("skipped_shared_32414", self.hits)
        self.assertNotIn("median_ms_shared_32414", self.hits)

    def test_temporary_probe_failure_retries_on_a_later_pass(self):
        from rs_moss import training

        self.base.device = torch.device("cuda", 0)
        self.base.valid_operand = lambda *_: True
        q = SimpleNamespace(device=self.base.device, ndim=4, is_cuda=True,
                            shape=(1,24,32414,128), size=lambda i: (1,24,32414,128)[i])
        free = 1024 * 2**20
        # Model one rejected length without loading a CUDA context. Do not
        # change the checkpoint graph partway through the current pass.
        with (patch.object(training, "select", return_value=self.base),
              patch.object(training, "qualify", side_effect=torch.cuda.OutOfMemoryError) as probe,
              patch.object(torch, "are_deterministic_algorithms_enabled", return_value=True),
              patch.object(torch, "_fused_sdp_choice", return_value=torch.nn.attention.SDPBackend.FLASH_ATTENTION.value),
              patch.object(torch.nn.functional, "scaled_dot_product_attention", return_value="native"),
              patch.object(torch.cuda, "mem_get_info", return_value=(free,4*free)) as mem,
              patch.object(torch.cuda, "memory_allocated", return_value=0),
              patch.object(torch.cuda, "memory_reserved", return_value=0),
              patch.object(torch.cuda, "get_per_process_memory_fraction", return_value=1.0)):
            sdpa = training.make_sdpa(self.hits)
            self.assertEqual(sdpa(q,q,q), "native")
            mem.return_value = (free*2,4*free)
            self.assertEqual(sdpa(q,q,q), "native")
            self.assertEqual(probe.call_count, 1)
            self.hits["checkpoint_pass"] += 1
            mem.return_value = (free+(127<<20),4*free)
            self.assertEqual(sdpa(q,q,q), "native")
            self.assertEqual(probe.call_count, 1)
            self.hits["checkpoint_pass"] += 1
            mem.return_value = (free+(128<<20),4*free)
            self.assertEqual(sdpa(q,q,q), "native")
            self.assertEqual(probe.call_count, 2)
            self.assertEqual(self.hits["probe_oom_32414"], 2)

    def test_stale_runner_is_verified_again(self):
        from rs_moss import training

        self.base.device = torch.device("cuda", 0)
        self.base.valid_operand = lambda *_: True
        q = SimpleNamespace(device=self.base.device, ndim=4, is_cuda=True,
                            shape=(1,24,37064,128), size=lambda i: (1,24,37064,128)[i])
        plain, room = SimpleNamespace(), [True]
        large = SimpleNamespace(stale=lambda: not room[0])

        def qualify(kernel, n, variant, choices, hits):
            hits[f"checks_{n}"] = 2
            return large if room[0] else plain

        with (patch.object(training, "select", return_value=self.base),
              patch.object(training, "qualify", side_effect=qualify) as probe,
              patch.object(torch, "are_deterministic_algorithms_enabled", return_value=True),
              patch.object(torch, "_fused_sdp_choice", return_value=torch.nn.attention.SDPBackend.FLASH_ATTENTION.value),
              patch.object(torch.autograd.Function, "apply", return_value="split"),
              patch.object(torch.cuda, "mem_get_info", return_value=(1<<30,4<<30)),
              patch.object(torch.cuda, "memory_allocated", return_value=0),
              patch.object(torch.cuda, "memory_reserved", return_value=0),
              patch.object(torch.cuda, "get_per_process_memory_fraction", return_value=1.0)):
            sdpa = training.make_sdpa(self.hits)
            for available, count in ((True, 1), (True, 1), (False, 2), (False, 2), (True, 2)):
                room[0] = available
                self.assertEqual(sdpa(q,q,q), "split")
                self.assertEqual(probe.call_count, count)

    def test_runtime_fault_propagates(self):
        with patch.object(routing, "probe", side_effect=RuntimeError("device fault")) as run:
            with self.assertRaisesRegex(RuntimeError, "device fault"):
                self.select(32414, "shared")
        self.assertEqual(run.call_count, 1)


if __name__ == "__main__":
    unittest.main()
