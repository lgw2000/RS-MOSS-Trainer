"""Host-only tests of high resolution placement and QKV audit integrity."""
import copy
import unittest

from rs_moss.budget import qkv_destination, ROW_BYTES
from summarize import load, check_packets
from verify_qkv import audit_probe, check_mode


class Placement(unittest.TestCase):
    def test_worst_case_admission(self):
        for rows in (1, 32414, 32415, 65537, 131073):
            n = rows * ROW_BYTES
            for key in "qkv":
                i = "qkv".index(key)
                self.assertIsNone(qkv_destination("mixed",key,i,n,n-1,n-1,False))
                self.assertEqual(qkv_destination("mixed",key,i,n,n,n,False),"vram")
                self.assertEqual(qkv_destination("mixed",key,i,n,n-1,n,False),"ram")
                self.assertIsNone(qkv_destination("ram",key,i,n,n,n,True))
                self.assertIsNone(qkv_destination("ram",key,i,n,n,n-1,False))
                self.assertIsNone(qkv_destination("vram",key,i,n,n-1,n,False))

    def test_not_for_ffn_or_probe(self):
        for mode in ("off","probe","unknown"):
            self.assertIsNone(qkv_destination(mode,"q",0,1,10,10,False))
        self.assertIsNone(qkv_destination("mixed","ffn_up_gate",0,1,10,10,False))
        self.assertIsNone(qkv_destination("mixed","q",0,0,10,10,False))

    def test_rotate_one_host_slot(self):
        for i in range(42):
            admitted = [key for key in "qkv" if qkv_destination("ram",key,i,10,100,100,False)]
            self.assertEqual(admitted, ["qkv"[i%3]])

    def test_prioritize_qk(self):
        for i in range(42):
            for mode in ("ram", "mixed"):
                def dest(key, spare, busy=False, credit=0):
                    return qkv_destination(mode,key,i,100,credit,spare,busy,prioritize_qk=True)
                for key in ("q", "k"):
                    self.assertEqual(dest(key, 100), "ram")
                    self.assertIsNone(dest(key, 99))
                    self.assertIsNone(dest(key, 100, True))
                    self.assertEqual(dest(key, 100, credit=100), "vram" if mode=="mixed" else "ram")
                self.assertIsNone(dest("v", 300, credit=300))
                self.assertIsNone(dest("ffn_up_gate", 300, credit=300))


class Audit(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ref = load("qzip_ref0")
        cls.probe = load("qzip_probe0")
        cls.mixed = load("qzip_mixed0")

    def test_compare_lengths_to_measured_packet(self):
        metrics, lengths = audit_probe(self.probe,self.ref)
        self.assertEqual(metrics["all"]["checked"],126)
        self.assertEqual(metrics["all"]["timing_samples"],27)
        for mode in ("ram","vram","mixed"):
            out = check_mode(load("qzip_"+mode+"0"),mode,"wide",self.ref,lengths)
            self.assertGreater(out["saved_qkv_GiB"],0)
        lengths = {k:v+1 for k,v in lengths.items()}
        with self.assertRaisesRegex(ValueError,"projection length"):
            check_mode(self.mixed,"mixed","wide",self.ref,lengths)

    def test_bad_round_trip_or_missing_samples(self):
        for patch in (dict(checked=False),dict(layer=1),dict(ms=[]),
                      dict(ms=[[float('nan'),1,2]]*3),dict(packed=0)):
            probe = copy.deepcopy(self.probe)
            probe["steps"][0]["transfer"]["qkv_probe"][0].update(patch)
            with self.assertRaises(ValueError):
                audit_probe(probe,self.ref)

    def test_bad_payload(self):
        r = self.mixed["steps"][1]["transfer"]
        for key in ("qkv_gpu_bytes","qkv_host_bytes","x_hits","v","proj_hits","extra"):
            with self.subTest(key=key), self.assertRaises(ValueError):
                check_packets({**r,key:r[key]+1})
        bad = copy.deepcopy(r)
        bad["qkv_items"][1] = bad["qkv_items"][0]
        with self.assertRaisesRegex(ValueError,"Duplicate"):
            check_packets(bad)

    def test_disallow_mislabeled_routes(self):
        for mode in ("ram", "vram", "ref"):
            with self.assertRaises(ValueError):
                check_mode(self.mixed,mode,"wide",self.ref)

    def test_guard_attention_and_workload(self):
        for key in ("flash","gpu","host_budget","rows","w_sent","limit","reuse"):
            run = copy.deepcopy(self.mixed)
            t = run["steps"][1]["transfer"]
            t[key] = False if key=="reuse" else t[key]-1
            with self.subTest(key=key),self.assertRaises(ValueError):
                check_mode(run,"mixed","wide",self.ref)


if __name__ == "__main__":
    unittest.main()
