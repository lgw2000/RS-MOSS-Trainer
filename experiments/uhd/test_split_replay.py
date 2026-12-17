"""Offline bounds and accounting checks for the two-stage checkpoint path."""
import unittest
from rs_moss.budget import (BLOCKS, ROW_BYTES, MiB, can_split, split_flash_reserve,
                            activate_codec, need_packet_codec)


class SplitTests(unittest.TestCase):
    def test_exact_fit(self):
        for rows in (1, 16399, 32414, 32415, 65537):
            size = rows * ROW_BYTES
            for i in range(BLOCKS):
                room = (BLOCKS - i + 1) * size
                self.assertTrue(can_split(i, size, room))
                self.assertFalse(can_split(i, size, room-1))
                # Input is already offloaded when attention proposes a save.
                left = split_flash_reserve(i, size)
                self.assertEqual(left, (2 * (BLOCKS-i) - 1) * size)
                self.assertGreaterEqual(left, size)

    def test_reject_bad_boundary(self):
        for i, size in ((0,0), (0,-1), (-1,1), (BLOCKS,1)):
            with self.assertRaises(ValueError):
                can_split(i, size, 0)
            with self.assertRaises(ValueError):
                split_flash_reserve(i, size)

    def test_raw_fallback(self):
        for rows in (32414, 32415):
            size = rows * ROW_BYTES
            for gib, expected in ((13, (28, 0)), (16, (42, 2)), (24, (42, 42))):
                room = gib * 1024 * MiB
                mid = flash = 0
                for i in range(BLOCKS):
                    split = can_split(i, size, room)
                    room -= size
                    if room >= size + split_flash_reserve(i, size):
                        room -= size
                        flash += 1
                    if split:
                        room -= size
                        mid += 1
                    self.assertGreaterEqual(room, (BLOCKS-i-1)*size)
                self.assertEqual((mid, flash), expected)

    def test_auto_counts_extra_boundaries(self):
        size = 32415 * ROW_BYTES
        budget = 16 << 30
        self.assertFalse(activate_codec("auto", 0, budget, size, BLOCKS))
        self.assertTrue(activate_codec("auto", 0, budget, size, 2*BLOCKS))
        self.assertTrue(need_packet_codec("auto", 3*BLOCKS, 0, budget, size))
        self.assertFalse(need_packet_codec("auto", 1, budget-size, budget, size))
