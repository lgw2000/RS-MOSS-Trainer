"""Regression checks against the saved UHD counters. No GPU or model needed."""
import unittest

from verify_backward import check_reuse, load, match_payload, replay_cost


class CrossoverTests(unittest.TestCase):
    def setUp(self):
        self.rows = [s["transfer"] for s in load("proj_ti_ab")["steps"]]
        self.off = self.rows[1]
        self.on = load("proj_ti_both")["steps"][1]["transfer"]

    def test_same_transfers_different_compute(self):
        check_reuse(self.rows, "101")
        match_payload(self.off, self.on)
        self.assertEqual(replay_cost(self.off)["replay_mac_percent_avoided"], 0)
        self.assertAlmostEqual(replay_cost(self.on)["replay_mac_percent_avoided"], 100*2/75)
        self.assertEqual(replay_cost(self.on)["reused"], 5)

    def test_reject_shifted_input_or_transfer(self):
        for k in ("packed", "a_sent", "w_sent", "returned", "extra", "gpu", "rows"):
            with self.subTest(key=k), self.assertRaisesRegex(ValueError, k):
                match_payload(self.off, {**self.on, k: self.on[k]+1})

    def test_reject_incomplete_counters_on_both_sides(self):
        for k in ("w_sent", "a_sent", "packed", "chunks", "compressed_chunks"):
            a, b = self.off.copy(), self.on.copy()
            del a[k], b[k]
            with self.subTest(key=k), self.assertRaisesRegex(ValueError, "Missing"):
                match_payload(a, b)

    def test_legacy_baseline_requires_single_packets(self):
        a = {"extra": 0, "proj": "off", **load("selective4")["steps"][0]["transfer"]}
        b = load("proj_pick")["steps"][0]["transfer"]
        with self.assertRaisesRegex(ValueError, "Missing packet counters"):
            match_payload(a, b)
        match_payload(a, b, legacy_single_packet=True)
        for key in ("chunks", "compressed_chunks", "a_sent", "returned", "w_sent", "rows"):
            with self.subTest(key=key), self.assertRaises(ValueError):
                match_payload(a, {**b, key:b[key]+1}, legacy_single_packet=True)

    def test_reject_wrong_order_or_ineffective_toggle(self):
        with self.assertRaises(ValueError):
            check_reuse(self.rows, "110")
        with self.assertRaises(ValueError):
            check_reuse([{**self.off, "reuse": True}], "1")
        with self.assertRaises(ValueError):
            check_reuse([{**self.off, "proj_hits": 1}], "0")


if __name__ == "__main__":
    unittest.main()
