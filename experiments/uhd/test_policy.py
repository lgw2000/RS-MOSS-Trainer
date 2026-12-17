import unittest

from rs_moss.budget import (MiB, PAGE, BLOCKS, ROW_BYTES, activate_codec, allowance,
                            need_packet_codec, spare_input, projection_fits)
from rs_moss.policy import Unsupported, fastest, shared_width


class BackwardTests(unittest.TestCase):
    def test_limited_scratch(self):
        for n in (1, 63, 65, 4097, 11263, 11264, 11265, 32414, 32415, 65537, 200001, 600000):
            nr = (n+127)//128*128
            for splits in range(1,9):
                width = shared_width(n, splits)
                self.assertGreater(width, 0)
                self.assertEqual(width % 64, 0)
                self.assertLessEqual(width, nr)
                self.assertLess(width*nr, 2**31)
                # BF16 score derivatives plus two FP32 partial gradients.
                self.assertLessEqual(width*nr*2 + 2*nr*128*4, splits*24*nr*128*4)
        self.assertEqual(shared_width(32414,2),11264)
        self.assertEqual(shared_width(32414,3),11264)
        self.assertEqual(shared_width(1,0),0)
        self.assertEqual(shared_width(0,3),0)
        self.assertEqual(shared_width(1<<25,3),0)

    def test_favor_small_workspace_on_near_tie(self):
        self.assertEqual(fastest(dict(base=[100,100],wide=[99,99],shared=[98,98])), 'base')
        self.assertEqual(fastest(dict(base=[110,110],wide=[100,100],shared=[99,99])), 'wide')
        self.assertEqual(fastest(dict(base=[105,105],wide=[102,102],shared=[96,96])), 'shared')
        self.assertEqual(fastest(dict(shared=[50,52])), 'shared')

    def test_ignore_invalid_timings(self):
        for times in ([], [1], [0,1], [-1,1], [1,float('nan')], [float('inf'),1]):
            self.assertEqual(fastest(dict(base=[100,100],shared=times)), 'base')
            with self.assertRaises(Unsupported):
                fastest(dict(base=times))


class BudgetTests(unittest.TestCase):
    def test_raw_reserve(self):
        for i in range(21,42):
            size=ROW_BYTES*32415
            needed=(43-i)*size
            self.assertTrue(spare_input('qkv',21,i,i,size,10,10+needed,42))
            self.assertFalse(spare_input('qkv',21,i,i,size,10,9+needed,42))
            self.assertFalse(spare_input('ffn',21,i-1,i,size,10,10+needed,42))
            self.assertFalse(spare_input('both',21,i,i,size,10,10+needed,41))
            self.assertFalse(spare_input('off',21,i,i,size,10,10+needed,42))

    def test_exact_credit(self):
        for rows in (1,4097,32415,65537):
            q=ROW_BYTES*rows
            f=16384*2*rows
            for key in ['q','k','v']:
                self.assertTrue(projection_fits('qkv',key,q,q,rows,False))
                self.assertFalse(projection_fits('qkv',key,q-1,q,rows,True))
                self.assertFalse(projection_fits('ffn',key,10*q,q,rows,True))
                self.assertFalse(projection_fits('both',key,q,q,rows,False,True))
                self.assertTrue(projection_fits('both',key,q,q,rows,True,True))
            for mode in ('group','both'):
                for available in (1,2,3,4):
                    budget=available*q
                    saved=[]
                    for key in ('q','k','v'):
                        if projection_fits(mode,key,budget,q,rows,False,started='q' in saved):
                            budget-=q
                            saved.append(key)
                    self.assertEqual(saved,['q','k','v'] if available>=3 else [])
            self.assertFalse(projection_fits('qkv','o',q,q,rows,True))
            self.assertFalse(projection_fits('qkv','ffn_up_gate',f,f,rows,False))
            self.assertFalse(projection_fits('ffn','ffn_up_gate',5*q,f,rows,False))
            self.assertTrue(projection_fits('ffn','ffn_up_gate',6*q,f,rows,False))

    def test_uhd(self):
        row = 32415
        size = row * ROW_BYTES
        gpu, host = allowance(row, 11520*MiB, 12<<30, 4096*MiB, 10<<30, workspace=22)
        self.assertEqual((gpu,host), (21,10<<30))
        self.assertTrue(activate_codec("auto",gpu,host,size,42))
        self.assertEqual(host//size - (BLOCKS-gpu),32)

    def test_odd_and_large(self):
        for row in [1, 4097, 16399, 32415, 65537, 131073]:
            gpu,host=allowance(row, 12000*MiB, 48<<30, 4096*MiB, 48<<30, workspace=22)
            self.assertLessEqual((BLOCKS-gpu)*row*ROW_BYTES,host)
            self.assertLessEqual(gpu*row*ROW_BYTES,4096*MiB)

    def test_low_host_guard(self):
        with self.assertRaises(MemoryError):
            allowance(32415, 6500*MiB, 1400*MiB, 4096*MiB, 10<<30, workspace=22)

    def test_no_unused_memory(self):
        gpu,host=allowance(16398, 12000*MiB, 15<<30, 4096*MiB, (10<<30)+500, workspace=22)
        self.assertEqual(gpu,42)
        self.assertEqual(host%PAGE,0)
        self.assertFalse(activate_codec("auto",gpu,host,16398*ROW_BYTES,42))

    def test_budget_stop(self):
        size=32414*ROW_BYTES
        target=63
        budget=10<<30
        used=0
        choices=[]
        for j in range(target):
            pack=need_packet_codec('auto',target-j,used,budget,size)
            choices.append(pack)
            used+=size*76//100 if pack else size
        self.assertEqual(sorted(choices,reverse=True),choices)
        self.assertTrue(any(choices))
        self.assertFalse(all(choices))
        self.assertLessEqual(used,budget)

    def test_manual_and_fallback(self):
        for mode in ('r','w','a','b'):
            for budget in (1,1000):
                self.assertEqual(need_packet_codec(mode,3,0,budget,5),mode in ('a','b'))
        for mode in ('xx','0'):
            with self.assertRaises(ValueError):
                need_packet_codec(mode,3,0,1,5)
        self.assertFalse(need_packet_codec('auto',3,1,16,5))

if __name__ == '__main__':
    unittest.main()
