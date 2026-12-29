"""Run with python -B finetune/check_paired_eval.py. No CUDA or model weights required."""
from pathlib import Path
import sys
import unittest

import torch
from paired_eval import add_lora, by_level, compare, draws, score


class PairedEval(unittest.TestCase):
    def test_draws(self):
        a, b = (list(draws((1, 2, 3, 3), 4, 8, 1)) for _ in range(2))
        for (x, s), (y, t) in zip(a, b, strict=True):
            self.assertTrue(torch.equal(x, y) and torch.equal(s, t))
        self.assertFalse(torch.equal(a[0][0], next(draws((1, 2, 3, 3), 5, 8, 1))[0]))
        # One sigma in each quantile bin of a logit-normal distribution.
        u = torch.special.ndtr(torch.cat([s for _, s in a]).double().logit())
        self.assertEqual((u * 8).floor().tolist(), list(range(8)))

    def test_compare(self):
        rng = torch.Generator().manual_seed(3)
        a = torch.rand((40, 4), generator=rng) + .3
        noise = torch.randn((40, 4), generator=rng) * .003
        same = compare(a.tolist(), (a + noise - noise.mean()).tolist(), 2000)
        self.assertFalse(same["clear"])
        # A shift far below the spread between images is still found.
        worse = compare(a.tolist(), (a + noise + .003).tolist(), 2000)
        self.assertTrue(worse["clear"] and worse["low"] > 0)
        self.assertEqual(worse["worse"] + worse["better"], 40)
        self.assertGreater(worse["worse"], 30)
        # A better mean can hide images that got worse.
        mixed = a.clone()
        mixed[:30] -= .01
        mixed[30:] += .02
        self.assertEqual([compare(a.tolist(), mixed.tolist(), 500)[k] for k in ("better", "worse")], [30, 10])
        with self.assertRaises(ValueError):
            compare([[1.]], [[float("nan")]])

    def test_by_level_finds_the_noise_level_that_differs(self):
        rng = torch.Generator().manual_seed(5)
        a = torch.rand((40, 4), generator=rng) + .3
        b = a + torch.randn((40, 4), generator=rng) * .003
        b[:, 3] += .004  # worse only at the highest noise level
        levels = by_level(a.tolist(), b.tolist(), 1000)
        self.assertEqual([x["clear"] for x in levels], [False, False, False, True])
        self.assertEqual([x["sigma"] for x in levels][1:3], [[.337, .5], [.5, .663]])
        # Every draw of an image falls in the bin reported for it.
        for k, (_, sigma) in enumerate(draws((1, 2, 3, 3), 4, 4, 1)):
            self.assertTrue(levels[k]["sigma"][0] - 1e-3 <= sigma.item() <= levels[k]["sigma"][1] + 1e-3)

    def test_tiny_model(self):
        sd = Path(__file__).resolve().parents[1] / ".runtime" / "accelerated"
        if not (sd / "library/moss_image_models.py").exists():
            self.skipTest("Run bootstrap.py for the tiny MOSS integration test")
        sys.path.insert(0, str(sd))
        self.addCleanup(sys.path.remove, str(sd))
        from library.moss_image_models import MossImage
        from networks import lora_generic
        torch.manual_seed(2)
        model = MossImage(dim=64, num_heads=2, num_layers=2, text_dim=32, ffn_dim=128, split_attn=True).eval()
        data = [(torch.randn(1, 32, 4, 6), torch.randn(1, 5, 32), torch.ones(1, 5, dtype=torch.int32))
                for _ in range(2)]
        bn = [torch.zeros(128), torch.ones(128)]

        def run():
            return score(model, data, bn, 3, 7, "cpu")

        base = run()
        network = lora_generic.create_network(1., 4, 2., None, None, model)
        for lora in network.unet_loras:
            torch.nn.init.normal_(lora.lora_up.weight, std=.1)
        network.apply_to(None, model, False, True)
        trained = run()
        state = {k: v.clone() for k, v in network.state_dict().items()}
        network.set_multiplier(0.)
        self.assertEqual(run(), base)
        # The hooks must match the network used in training.
        handles = add_lora(model, state)
        observed = run()
        for handle in handles:
            handle.remove()
        self.assertEqual(run(), base)
        self.assertNotEqual(observed, base)
        for a, b in zip(sum(observed, []), sum(trained, []), strict=True):
            self.assertAlmostEqual(a, b, places=5)
        with self.assertRaises(ValueError):
            add_lora(model, {"lora_unet_missing.lora_down.weight": torch.zeros(1, 1)})


if __name__ == "__main__":
    unittest.main()
