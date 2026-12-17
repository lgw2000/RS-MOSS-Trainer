"""Bounds and regression checks for the optional row pipeline."""
import unittest
from rs_moss.ops.row_encode import ranges
from verify_projection import verify_dispatch, paired_summary, check_edges, packed_summary
from summarize import load


class Projection(unittest.TestCase):
    def test_rows(self):
        for width in (128, 2048, 3072, 4096):
            for length in (1, width-1, width, width+1, 2*width, 2*width+width//2, 32414, 32415):
                cursor = 0
                for start, end in ranges(length, width):
                    self.assertEqual(start,cursor)
                    self.assertEqual(start % width,0)
                    self.assertGreater(end,start)
                    self.assertLessEqual(end-start, 3*width//2)
                    self.assertGreaterEqual(end-start, min(length,width//2))
                    cursor = end
                self.assertEqual(cursor,length)

    def test_full_dispatch(self):
        rec = load("tshared0")["steps"][0]["transfer"]
        trial = dict(rec, projection_rows=2048,row_rejected=0,row_calls=126)
        verify_dispatch(rec,trial,2048)
        for field, bad in (("row_calls",125), ("row_rejected",1), ("projection_rows",1024),
                           ("direct_fallback",1), ("a_sent",0)):
            with self.subTest(field=field), self.assertRaises(ValueError):
                verify_dispatch(rec,{**trial,field:bad},2048)

    def test_paired_rejects_incomplete_results(self):
        data = load("paired_common0")
        def check():
            return paired_summary(data,data["gpu"],2048,48)
        self.assertEqual(check()["pairs"],288)
        first = data["cases"][0]
        first["packet_bytes"] -= 1
        with self.assertRaises(ValueError):
            check()
        first["packet_bytes"] += 1
        timed = data["cases"][-1]
        timed["wins"] += 1
        with self.assertRaises(ValueError):
            check()
        timed["wins"] -= 1
        timed["rows_ms"].pop()
        with self.assertRaises(ValueError):
            check()

    def test_edge_paths(self):
        data = load("edge_once0")
        self.assertIs(check_edges(data,data["gpu"]),data)
        for field in ("odd_tail","partial_block","offset","dense_retries","rejected","signatures"):
            with self.subTest(field=field), self.assertRaises(ValueError):
                check_edges({**data,field:0},data["gpu"])

    def test_matched_decode(self):
        for idx in '01':
            data = load("decode_once"+idx)
            def check():
                return packed_summary(data,data["gpu"],2048,compare_decode=True)
            self.assertEqual(check()["decode_groups_per_weight"],[254]*3)
            target = data["cases"][1]["results"]["once_128_64_8_1"]
            for key, value in (("wrong_out",1),("wrong_base",1),("workspace",0),
                               ("packet",1),("median_ms",0),("wall_ms",[])):
                saved = target[key]
                target[key] = value
                with self.subTest(field=key), self.assertRaises(ValueError):
                    check()
                target[key] = saved
