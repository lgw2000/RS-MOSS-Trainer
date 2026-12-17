"""Offline negatives for the local 4K direct replay audit."""
import unittest
from summarize import load
from verify_qk_fusion import placement, microbench, paired_probes, routes


class FusionReport(unittest.TestCase):
    def setUp(self):
        self.ref = load("qfusion_control0")
        self.new = load("qfusion_direct0")

    def test_counts(self):
        measurements = placement(self.ref,self.new)
        self.assertEqual([d["total"] for d in measurements], [9,11,10])
        for item in measurements:
            self.assertLess(item["packed_bytes"], item["projection_bytes"])
            self.assertGreater(item["transfer_bytes"], item["packed_bytes"])
        with self.assertRaisesRegex(ValueError, "device count"):
            self.new["steps"][1]["transfer"]["direct_gpu"] -= 1
            placement(self.ref,self.new)

    def test_no_instrumentation_in_step_times(self):
        for run in (self.ref, self.new):
            run["steps"][1]["transfer"]["qk_probe"] = []
        with self.assertRaisesRegex(ValueError, "Instrumented"):
            placement(self.ref,self.new)

    def test_transfer_volume(self):
        self.new["steps"][2]["transfer"]["returned"] += 1
        with self.assertRaisesRegex(ValueError, "transfer policy"):
            placement(self.ref,self.new)

    def test_same_projections(self):
        with self.assertRaisesRegex(ValueError, "allocation"):
            self.new["steps"][1]["transfer"]["qkv_items"][0][-1] -= 1
            placement(self.ref,self.new)

    def test_fallback(self):
        with self.assertRaisesRegex(ValueError, "direct path"):
            self.new["steps"][2]["transfer"]["direct_fallback"] = 1
            placement(self.ref,self.new)

    def test_median(self):
        data = load("qfusion_kernel0")
        self.assertEqual(len(microbench(data,self.ref["gpu"])),2)
        with self.assertRaisesRegex(ValueError, "measurement"):
            data["trials"][-1]["ms"]["fused"].pop()
            microbench(data,self.ref["gpu"])

    def test_paired_measurement(self):
        p = load("qfusion_probe0")
        self.assertEqual(paired_probes(p,self.new)["all"]["packets"], 20)
        p["steps"][1]["transfer"]["qk_probe"].pop()
        with self.assertRaisesRegex(ValueError, "Unmeasured"):
            paired_probes(p, self.new)

    def test_duplicate_probe(self):
        p = load("qfusion_probe0")
        items = p["steps"][0]["transfer"]["qk_probe"]
        items[-1] = items[0]
        with self.assertRaisesRegex(ValueError, "non-exact packet"):
            paired_probes(p,self.new)

    def test_wrong_result(self):
        p = load("qfusion_probe0")
        p["steps"][1]["output"]["sha256"] = "0"*64
        with self.assertRaisesRegex(ValueError, "changed output"):
            paired_probes(p,self.new)

    def test_nonfinite_probe_time(self):
        p = load("qfusion_probe0")
        p["steps"][0]["transfer"]["qk_probe"][0]["ms"]["direct"][0] = float("nan")
        with self.assertRaisesRegex(ValueError, "timing"):
            paired_probes(p,self.new)

    def test_bad_mixed_payload(self):
        p = load("verify_qk_routes_0")
        self.assertEqual(routes(p, self.ref["gpu"]), 6)
        next(r for r in p["checks"] if r["pattern"] == "tail")["compressed_chunks"] = [True,True]
        with self.assertRaisesRegex(ValueError, "Route test"):
            routes(p, self.ref["gpu"])

    def test_no_kernel_switch(self):
        with self.assertRaisesRegex(ValueError, "Changed backward"):
            self.new["kernels"]["selected_32415"] = "other"
            placement(self.ref,self.new)

    def test_missing_rotary(self):
        with self.assertRaisesRegex(ValueError, "rotary"):
            self.new["kernels"]["rotary"] += 1
            placement(self.ref,self.new)


if __name__=="__main__":
    unittest.main()
