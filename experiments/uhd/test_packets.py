"""CPU-only regressions against the short recorded UHD audits."""
import unittest
from unittest.mock import patch

from verify_packets import audit, cache_summary, check_match, check_step, load, typed


class PacketReport(unittest.TestCase):
    def test_weight_cache_cost_is_separate_from_transfers(self):
        raw, stream = load("traw0"), load("tstream0")
        raw["weight_cache"] = {}
        self.assertEqual(cache_summary(raw, "unused")["extra_pinned_GiB"], 0)
        stream["weight_cache"] = dict(prepared=40, raw_weight_bytes=9059696640,
                                      weight_cache_bytes=6640272624, init_seconds=2.28)
        self.assertAlmostEqual(cache_summary(stream, "unused")["extra_pinned_GiB"], 6.18, places=2)
        stream["weight_cache"]["prepared"] -= 1
        with self.assertRaises(ValueError):
            cache_summary(stream, "unused")

    def test_recompute_placement(self):
        raw, stream = load("traw0"), load("tstream0")
        check_match(raw, stream, ("gpu","workspace","a_calls","a_raw","w_calls","w_raw"))
        a,b = audit(raw,"raw"), audit(stream,"stream")
        self.assertLess(b["total_transfer_GiB"], a["total_transfer_GiB"])
        self.assertEqual(b["qkv_host_roundtrip_GiB"], 0)
        with self.assertRaises(ValueError):
            audit(stream, "raw")

    def test_local_packets_are_not_transfers(self):
        local = load("tlocal0")
        a,b = audit(local,"local"), audit(load("tstream0"),"stream")
        self.assertEqual(a["total_transfer_GiB"], b["total_transfer_GiB"])
        self.assertGreater(a["qkv_gpu_GiB"], 0)
        self.assertEqual(a["qkv_host_roundtrip_GiB"], 0)
        r = local["steps"][-1]["transfer"]
        r["a_sent"] += r["qkv_gpu_bytes"]
        r["returned"] = r["a_sent"]
        with self.assertRaises(ValueError):
            check_step(r,"local")

    def test_one_missing_projection_invalidates_full_run(self):
        run = load("tshared1")
        self.assertTrue(all(sum(n.values()) == 126 for n in audit(run,"shared")["qkv_per_projection"]))
        run["steps"][1]["transfer"]["v_replay"] -= 1
        with self.assertRaises(ValueError):
            audit(run,"shared")

    def test_pipeline_was_exercised(self):
        r = load("tshared0")["steps"][1]["transfer"]
        for field in ("rotary_calls","swaps","packed_add","direct_host","direct_bytes","compressed_chunks"):
            with self.subTest(field=field), self.assertRaises(ValueError):
                check_step({**r,field:r[field]-1}, "shared")

    def test_reject_unmatched_kernel(self):
        a,b = load("tctrl1"),load("tflow1")
        b["kernels"]["selected_32415"] = "unverified"
        with self.assertRaises(ValueError):
            check_match(a,b,())

    def test_hooks_require_full_restoration(self):
        snapshots, hooks = load("typed_tensor0"), load("typed_hooks0")
        hooks["runs"][0]["steps"][-1]["restored"] -= 1
        with patch("verify_packets.load", side_effect=[snapshots,hooks]), self.assertRaises(ValueError):
            typed(snapshots["gpu"],"0")


if __name__ == "__main__":
    unittest.main()
