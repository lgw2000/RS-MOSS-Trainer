"""CPU tests for --even-noise. Its places are tested in test_schedule.py, and check_midrun.py runs it through the real sd-scripts loop."""
from contextlib import ExitStack
import math
import sys
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from rs_moss.levels import KEY, Even

MEAN, STD = -1.09, 0.95


def draw(weighting_scheme, batch_size, logit_mean=None, logit_std=None, mode_scale=None):
    """As sd-scripts draws it: on the CPU, from the torch generator."""
    if weighting_scheme == "logit_normal":
        return torch.normal(mean=logit_mean, std=logit_std, size=(batch_size,), device="cpu").sigmoid()
    return torch.rand(size=(batch_size,), device="cpu")


class Data:
    """What the hook reads of an sd-scripts dataset: one picture per item."""

    def __init__(self, paths):
        self.image_data = {str(i): SimpleNamespace(absolute_path=p) for i, p in enumerate(paths)}
        self.bucket_manager = SimpleNamespace(buckets=[[str(i) for i in range(len(paths))]])
        self.buckets_indices = [SimpleNamespace(bucket_index=0, batch_index=i, bucket_batch_size=1) for i in range(len(paths))]

    def __getitem__(self, index):
        return {"captions": [self.image_data[str(index)].absolute_path]}


class LevelTests(unittest.TestCase):
    def setUp(self):
        self.utils = SimpleNamespace(compute_density_for_timestep_sampling=draw)
        library, dataset = ModuleType("library"), ModuleType("library.dataset")
        library.dataset, dataset.BaseDataset = dataset, Data
        self.enterContext(patch.dict(sys.modules, {"library": library, "library.dataset": dataset}))
        self.fetch = Data.__getitem__
        self.stack = self.enterContext(ExitStack())
        self.even = Even()
        self.even.install(self.stack, self.utils)
        self.kw = dict(weighting_scheme="logit_normal", batch_size=1, logit_mean=MEAN, logit_std=STD, mode_scale=None)

    def level(self, place):
        self.even.take({KEY: place})
        u = self.utils.compute_density_for_timestep_sampling(**self.kw)
        self.even.check()
        return u

    def test_draw(self):
        torch.manual_seed(7)
        stock = draw(**self.kw)
        after = torch.get_rng_state()
        torch.manual_seed(7)
        u = self.level(0.5)
        # The stock draw was made and dropped: every later random number is the one of a run without the option.
        self.assertTrue(torch.equal(torch.get_rng_state(), after))
        self.assertEqual((u.shape, u.dtype, u.device.type), (stock.shape, stock.dtype, "cpu"))
        self.assertAlmostEqual(float(u), 1 / (1 + math.exp(-MEAN)), places=6)
        self.assertNotAlmostEqual(float(u), float(stock), places=3)
        # Without a place it is the stock draw.
        torch.manual_seed(7)
        self.assertTrue(torch.equal(self.utils.compute_density_for_timestep_sampling(**self.kw), stock))
        self.assertEqual(self.even.used, 1)
        # The arguments may also come by position, as the stock signature allows.
        self.even.take({KEY: 0.5})
        self.assertEqual(float(self.utils.compute_density_for_timestep_sampling("logit_normal", 1, MEAN, STD, None)), float(u))
        self.even.check()

    def test_distribution_is_the_stock_one(self):
        n = 20000
        logits = torch.cat([self.level((k + .5) / n) for k in range(n)]).double().logit()
        self.assertAlmostEqual(float(logits.mean()), MEAN, places=3)
        self.assertAlmostEqual(float(logits.std()), STD, places=2)
        torch.manual_seed(1)
        stock = torch.cat([draw(**self.kw) for _ in range(n)]).double()
        even = torch.cat([self.level((k + .5) / n) for k in range(n)]).double()
        for cut in (.05, .15, .25, .45, .7):  # Shares of the steps below a level, such as 0.7: noise level above 0.3.
            self.assertAlmostEqual(float((even < cut).double().mean()), float((stock < cut).double().mean()), delta=.012)
        # A higher place is a lower noise level, and the ends stay inside the scheduler's 1000 steps.
        self.assertTrue(bool((even[1:] >= even[:-1]).all()))
        for place in (0.0, 1e-12, 1 - 1e-12):
            self.assertTrue(0 < int(self.level(place) * 1000) < 1000)

    def test_refuses_what_it_cannot_place(self):
        self.even.take({KEY: .3})
        with self.assertRaises(ValueError):
            self.utils.compute_density_for_timestep_sampling(**dict(self.kw, batch_size=2))
        self.even.take({KEY: .3})
        with self.assertRaises(ValueError):
            self.utils.compute_density_for_timestep_sampling(**dict(self.kw, weighting_scheme="mode"))
        with self.assertRaises(RuntimeError):  # An item that did not come from the sampler.
            self.even.take({})
        self.even.take({KEY: .3})
        with self.assertRaises(RuntimeError):  # A trainer that draws its level elsewhere.
            self.even.check()

    def test_places_travel_with_their_items(self):
        data = Data(["/a.png", "/b.png", "/c.png"])
        self.assertNotIn(KEY, data[1])  # Fetched by something else than training.
        # The loader is one item ahead of training.
        self.even.put(.25, "/c.png")
        self.even.put(.75, "/a.png")
        first, second = data[2], data[0]
        self.assertEqual((first[KEY], second[KEY], first["captions"]), (.25, .75, ["/c.png"]))
        self.assertAlmostEqual(float(self.level(first[KEY]).logit()), MEAN - .6745 * STD, places=3)
        self.even.put(.5, "/a.png")
        with self.assertRaises(RuntimeError):
            data[1]
        self.stack.close()
        self.assertIs(Data.__getitem__, self.fetch)
        self.assertIs(self.utils.compute_density_for_timestep_sampling, draw)


if __name__ == "__main__":
    unittest.main()
