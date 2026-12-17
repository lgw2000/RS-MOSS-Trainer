"""Offline checks for grid, overlap blending, and training cache keys."""
import unittest

import torch

from compare import encoding
from rs_moss.tiled import cache_suffix, starts, tiled


class Tiles(unittest.TestCase):
    def test_cache_key(self):
        names = {cache_suffix(t, o) for t, o in [(1280, 192), (1280, 128), (1024, 192)]}
        self.assertEqual(len(names), 3)
        self.assertFalse(any(name.endswith("_moss.npz") for name in names))
        self.assertEqual(encoding({"tile": "1280"}), (1280, 192))
        self.assertNotEqual(encoding({"tile": "1280", "overlap": "128"}), (1280, 192))
        self.assertIsNone(encoding({"tile": None}))

    def test_starts(self):
        for length in (8, 1280, 1288, 2048, 2160, 3840, 4096, 8200):
            grid = starts(length, 1280, 192)
            self.assertEqual((grid[0], grid[-1]), (0, max(length - 1280, 0)))
            self.assertTrue(all(i % 8 == 0 for i in grid))
            self.assertTrue(all(0 < b - a <= 1280 - 192 for a, b in zip(grid, grid[1:])))

    def test_invalid(self):
        for args in ((1280, 192, 192), (2161, 1280, 192), (2160, 1280, 0), (2160, 1280, 191)):
            with self.assertRaises(ValueError):
                starts(*args)

    def test_blending(self):
        def down(x):
            return x[..., ::8, ::8]
        for h, w in [(24, 40), (40, 136), (72, 128), (216, 384)]:
            img = torch.arange(h * w, dtype=torch.float32).view(1, 1, h, w)
            torch.testing.assert_close(tiled(down, img, tile=64, overlap=16), down(img))
