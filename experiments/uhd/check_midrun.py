"""CPU check of --save-every-steps and --crop against the real sd-scripts training loop.

Runs train.py's own Trainer with a toy network, real datasets, Accelerate and AdamW.
A run resumed from the middle of an epoch must see the same images, captions, flips
and noise as the uninterrupted run, and finish with identical weights.

    python check_midrun.py [--runtime PATH_TO_SD_SCRIPTS]
"""

import argparse
from contextlib import nullcontext
import json
from pathlib import Path
import shutil
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
import torch

import train

HERE = Path(__file__).resolve().parent
parser = argparse.ArgumentParser()
parser.add_argument("--runtime", type=Path, default=HERE / ".runtime/stock")
OPTIONS, REST = parser.parse_known_args()
IMAGES, REPEATS = 7, 2


class Net(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.zeros(3))
        self.shift = torch.nn.Parameter(torch.zeros(1))

    def apply_to(self, *args):
        pass

    def prepare_optimizer_params(self, text_lr, unet_lr, lr):
        return [dict(params=list(self.parameters()), lr=lr)]

    def prepare_grad_etc(self, *args):
        self.requires_grad_(True)

    def on_epoch_start(self, *args):
        self.train()

    def enable_gradient_checkpointing(self):
        pass

    def get_trainable_params(self):
        return self.parameters()

    def save_weights(self, path, dtype, metadata):
        from safetensors.torch import save_file

        save_file({k: v.detach().clone() for k, v in self.state_dict().items()}, path, {"step": metadata["ss_steps"]})


class Frozen(torch.nn.ParameterList):
    device, dtype = torch.device("cpu"), torch.float32

    def __init__(self):  # sd-scripts reads the third parameter
        super().__init__(torch.zeros(1) for _ in range(3))
        self.rope = torch.nn.Identity()

    def enable_gradient_checkpointing(self):
        pass


def toy_trainer(log):
    import library.strategy_base as base
    import train_network

    class Tokenize(base.TokenizeStrategy):
        def tokenize(self, text):
            return [torch.tensor([[sum(map(ord, text)) % 997, len(text)]])]

    class Toy(train_network.NetworkTrainer):
        def train(self, args):
            # Read images each step, so flips and captions use the Python RNG.
            args.cache_latents = args.cache_latents_to_disk = False
            super().train(args)

        def assert_extra_args(self, args, train_group, val_group):
            pass

        def load_target_model(self, args, dtype, accelerator):
            return "toy", *(Frozen() for _ in range(3))

        def get_tokenize_strategy(self, args):
            return Tokenize()

        def get_tokenizers(self, strategy):
            return [None]

        def get_latents_caching_strategy(self, args):
            return None

        def get_text_encoding_strategy(self, args):
            return base.TextEncodingStrategy()

        def shift_scale_latents(self, args, latents):
            return latents

        def sample_images(self, *args):
            pass

        def get_sai_model_spec(self, args):
            return {}

        def process_batch(self, batch, text_encoders, unet, network, *args, **kwargs):
            # MOSS crops here. The toy's images stand in for latents.
            batch["alpha_masks"] = batch["images"][:, 0].float()
            image = self.shift_scale_latents(args, batch["images"].float())[0]
            if not torch.equal(batch["alpha_masks"][0], image[0]):
                raise RuntimeError("mask and image windows differ")
            if image.shape != batch["images"][0].shape and "forward" not in vars(unet.rope):
                raise RuntimeError("cropped without matching positions")
            tokens = batch["input_ids_list"][0].float().flatten()
            # The same kinds of draws as MOSS: device noise, then a CPU noise level.
            noise = torch.randn_like(image)
            level = torch.normal(0.0, 1.0, (1,)).sigmoid()
            log.append((tuple(image.shape), round(image.mean().item(), 6), round(image[..., :8].mean().item(), 6), tokens.tolist(),
                        noise[0, 0, 0].item(), level.item()))
            mixed = ((1 - level) * image + level * noise).mean((1, 2))
            wanted = (noise - image).mean((1, 2)) + tokens.mean() / 997
            return ((network(mixed) if callable(getattr(network, "forward", None)) else 0) - wanted).square().mean()

    Net.forward = lambda self, x: x * self.weight + self.shift
    return Toy


class MidrunTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.stack = tempfile.TemporaryDirectory()
        cls.root = Path(cls.stack.name)
        runtime = cls.root / "runtime"
        runtime.mkdir()
        (runtime / "stock").symlink_to(OPTIONS.runtime.resolve())
        (runtime / "revision").write_text(train.COMMIT)
        images = cls.root / "images"
        images.mkdir()
        rng = np.random.default_rng(0)
        for i in range(IMAGES):
            size = (64, 96) if i % 2 else (96, 64)
            Image.fromarray(rng.integers(0, 256, (*size, 3), dtype=np.uint8)).save(images / f"{i}.png")
            (images / f"{i}.txt").write_text(", ".join(f"tag{i}{j}" for j in range(5)))
        cls.data = cls.root / "data.toml"
        cls.data.write_text(f"""
[general]
caption_extension = ".txt"
shuffle_caption = true
flip_aug = true
[[datasets]]
resolution = 96
enable_bucket = true
bucket_reso_steps = 32
min_bucket_reso = 32
max_bucket_reso = 128
[[datasets.subsets]]
image_dir = "{images}"
num_repeats = {REPEATS}
caption_dropout_rate = 0.3
""")
        cls.model = cls.root / "model"
        cls.model.write_text("")
        cls.patches = [
            patch.object(train, "RUNTIME", runtime),
            patch.object(torch.cuda, "device_count", lambda: 1),
            patch.object(torch.cuda, "is_bf16_supported", lambda: True),
        ]
        for p in cls.patches:
            p.start()
        sys.path.insert(0, str((runtime / "stock").resolve()))
        import moss_image_train_network as mt

        cls.log = []
        cls.patches.append(patch.object(mt, "MossImageNetworkTrainer", toy_trainer(cls.log)))
        cls.patches[-1].start()
        module = types.ModuleType("networks.lora_generic")
        module.create_network = lambda *args, **kwargs: Net()
        sys.modules["networks.lora_generic"] = module
        cls.full, cls.full_log = cls.run_training("full", "--save-every-steps", "4", "--save-state")

    @classmethod
    def tearDownClass(cls):
        for p in reversed(cls.patches):
            p.stop()
        cls.stack.cleanup()

    @classmethod
    def run_training(cls, name, *extra, epochs=3):
        cls.log.clear()
        output = cls.root / name
        argv = ["train.py", "--mode", "stock", "--epochs", str(epochs), "--lr", "0.05", "--output", str(output)]
        for key in ("dit", "text-encoder", "vae"):
            argv += ["--" + key, str(cls.model)]
        # A real run is a new process. Clear what sd-scripts and Accelerate keep globally.
        import library.strategy_base as base
        from accelerate.state import AcceleratorState

        AcceleratorState._reset_state(True)
        with (patch.object(base.TokenizeStrategy, "_strategy", None),
              patch.object(base.TextEncodingStrategy, "_strategy", None),
              patch.object(sys, "argv", argv + ["--dataset", str(cls.data), *extra])):
            train.main()
        return output, list(cls.log)

    def weights(self, path):
        from safetensors.torch import load_file

        return {k: v.numpy().tobytes() for k, v in load_file(path).items()}

    def test_resume(self):
        size = IMAGES * REPEATS
        self.assertEqual(len(self.full_log), 3 * size)
        # Two newest snapshots stay. The LoRA files all stay.
        kept = sorted(p.name for p in self.full.glob("*-step*-state*"))
        self.assertEqual(kept, ["moss_lora-step00000036-state", "moss_lora-step00000040-state"])
        self.assertEqual(len(list(self.full.glob("*-step*.safetensors"))), 10)
        with patch("rs_moss.midrun.shutil.rmtree"):
            every, log = self.run_training("every", "--save-every-steps", "1")
        self.assertEqual(log, self.full_log)
        # First step, around both epoch ends, and one step before the last.
        for step in (1, 13, 14, 15, 27, 28, 29, 41):
            with self.subTest(step=step):
                state = every / f"moss_lora-step{step:08d}-state"
                resumed, log = self.run_training(f"resumed{step}", "--resume", str(state), "--save-every-steps", "20")
                self.assertEqual(log, self.full_log[step:])
                self.assertEqual(self.weights(resumed / "moss_lora.safetensors"),
                                 self.weights(self.full / "moss_lora.safetensors"))
                for total in (20, 40):
                    if total > step:
                        self.assertEqual(self.weights(resumed / f"moss_lora-step{total:08d}.safetensors"),
                                         self.weights(self.full / f"moss_lora-step{total:08d}.safetensors"))

    def test_resume_twice(self):
        # Two interruptions, the second inside a run that was itself resumed.
        with patch("rs_moss.midrun.shutil.rmtree"):
            first, _ = self.run_training("a", "--save-every-steps", "9")
            second, _ = self.run_training("b", "--save-every-steps", "11", "--resume",
                                          str(first / "moss_lora-step00000009-state"))
        _, log = self.run_training("c", "--resume", str(second / "moss_lora-step00000022-state"))
        self.assertEqual(log, self.full_log[22:])

    def test_epoch_state(self):
        # Epoch-end states also continue with the same order as an uninterrupted run.
        _, log = self.run_training("epoch", "--resume", str(self.full / "moss_lora-000001-state"))
        self.assertEqual(log, self.full_log[IMAGES * REPEATS:])

    def test_default_run_is_unchanged(self):
        from rs_moss import midrun

        _, plain = self.run_training("plain")
        self.assertEqual(plain, self.full_log)
        from torch.utils.data import RandomSampler

        with patch.object(midrun, "tracked", side_effect=lambda *args: nullcontext([])):
            _, stock = self.run_training("stock_order", epochs=1)
        self.assertEqual(stock, self.full_log[:IMAGES * REPEATS])
        self.assertIs(torch.utils.data.dataloader.RandomSampler, RandomSampler)

    def test_resume_with_crop(self):
        # 256 pixels at 4 per "token" are 64 tokens, so the 64x96 images are cropped.
        crop = "--crop", "256", "--crop-rate", "0.5"
        with patch("rs_moss.window.PATCH", 4), patch("rs_moss.midrun.shutil.rmtree"):
            full, whole_log = self.run_training("crop", *crop, "--save-every-steps", "5")
            self.assertNotEqual(whole_log, self.full_log)
            for step in (5, 15, 40):
                with self.subTest(step=step):
                    state = full / f"moss_lora-step{step:08d}-state"
                    resumed, log = self.run_training(f"crop{step}", *crop, "--resume", str(state))
                    self.assertEqual(log, whole_log[step:])
                    self.assertEqual(self.weights(resumed / "moss_lora.safetensors"),
                                     self.weights(full / "moss_lora.safetensors"))

    def test_schedule(self):
        """Real sd-scripts datasets: small phase first, each image once, also after a resume."""
        from collections import Counter, defaultdict

        images = self.root / "scheduled"
        images.mkdir()
        rng = np.random.default_rng(1)
        sizes = [(400, 400), (600, 400), (400, 600), (900, 380), (384, 384), (500, 450), (640, 420), (200, 300)]
        for i, size in enumerate(sizes):
            Image.fromarray(rng.integers(0, 256, (*size[::-1], 3), dtype=np.uint8)).save(images / f"{i}.png")
            (images / f"{i}.txt").write_text("x" * (i + 1))
        data = self.root / "scheduled.toml"
        data.write_text(f"""
[general]
caption_extension = ".txt"
enable_bucket = true
bucket_no_upscale = true
bucket_reso_steps = 16
[[datasets]]
[[datasets.subsets]]
image_dir = "{images}"
num_repeats = 1
""")
        from library.dataset import BucketManager

        entries = {256: 2, 320: 1, 384: 1}
        expected = {i: Counter() for i in range(len(sizes))}
        shapes = defaultdict(list)
        for i, size in enumerate(sizes):
            for area, weight in entries.items():
                (w, h), _, _ = BucketManager(True, (area, area), None, None, 16).select_bucket(*size)
                expected[i][h, w] += weight
                shapes[i].append((h, w))
                self.assertLess(abs(w / h - size[0] / size[1]) / (size[0] / size[1]), 0.07)
        extra = "--schedule", "256:2,320:1,384:1"
        with patch.object(type(self), "data", data), patch("rs_moss.midrun.shutil.rmtree"):
            full, log = self.run_training("plan", *extra, "--save-every-steps", "3", "--save-state", epochs=5)
            self.assertEqual(len(log), 5 * len(sizes))
            views = defaultdict(list)
            for epoch in range(5):
                rows = log[epoch * len(sizes):(epoch + 1) * len(sizes)]
                self.assertEqual(sorted(r[3][1] for r in rows), list(range(1, len(sizes) + 1)))
                # Half the images at 256, then a quarter each at 320 and 384.
                phases = [0] * 4 + [1] * 2 + [2] * 2
                for r, phase in zip(rows, phases):
                    self.assertEqual(r[0][1:], shapes[int(r[3][1]) - 1][phase])
                for r in rows:
                    views[int(r[3][1]) - 1].append(r[0][1:])
            for i, seen in views.items():
                self.assertEqual(Counter(seen[:4]), expected[i])
                self.assertEqual(seen[4], seen[0])
            for step in (3, 9, 24, 27):
                with self.subTest(step=step):
                    state = full / f"moss_lora-step{step:08d}-state"
                    resumed, part = self.run_training(f"plan{step}", *extra, "--resume", str(state), epochs=5)
                    self.assertEqual(part, log[step:])
                    self.assertEqual(self.weights(resumed / "moss_lora.safetensors"),
                                     self.weights(full / "moss_lora.safetensors"))
            _, part = self.run_training("plan_epoch", *extra, "--resume",
                                        str(full / "moss_lora-000002-state"), epochs=5)
            self.assertEqual(part, log[2 * len(sizes):])
            with self.assertRaises(ValueError):
                self.run_training("plan_other", "--schedule", "256:1,384:1", "--resume",
                                  str(full / "moss_lora-step00000009-state"), epochs=5)

    def test_schedule_by_size(self):
        """The largest originals of each skin get the high resolution, also after a resume."""
        images = self.root / "skin_images"
        images.mkdir()
        rng, names = np.random.default_rng(2), []
        for skin in "ab":
            for kind, size in (("stand0", (300, 400)), ("stand1", (400, 300)), ("cut", (600, 340)), ("inter", (500, 500))):
                Image.fromarray(rng.integers(0, 256, (*size[::-1], 3), dtype=np.uint8)).save(images / f"{skin}_{kind}.png")
                names.append(kind)
                (images / f"{skin}_{kind}.txt").write_text("x" * len(names))
        data = self.root / "skins.toml"
        data.write_text(f"""
[general]
caption_extension = ".txt"
enable_bucket = true
bucket_no_upscale = true
bucket_reso_steps = 16
[[datasets]]
[[datasets.subsets]]
image_dir = "{images}"
num_repeats = 1
""")
        extra = "--schedule", "256:75%,384:25%", "--schedule-by", "size", "--schedule-group", "^([ab])_"
        with patch.object(type(self), "data", data), patch("rs_moss.midrun.shutil.rmtree"):
            full, log = self.run_training("skins", *extra, "--save-every-steps", "3", "--save-state", epochs=3)
            for epoch in range(3):
                rows = log[8 * epoch:8 * epoch + 8]
                self.assertEqual(sorted(r[3][1] for r in rows), list(range(1, 9)))
                self.assertEqual([names[int(r[3][1]) - 1] == "inter" for r in rows], [False] * 6 + [True] * 2)
                self.assertEqual([r[0][1:] == (384, 384) for r in rows], [False] * 6 + [True] * 2)
            resumed, part = self.run_training("skins_again", *extra, "--resume",
                                              str(full / "moss_lora-step00000015-state"), epochs=3)
            self.assertEqual(part, log[15:])
            import json
            listing = self.root / "skins.json"
            listing.write_text(json.dumps({str(p): p.name[0] for p in images.glob("*.png")}))
            _, listed = self.run_training("skins_listed", *extra[:5], str(listing), epochs=3)
            self.assertEqual(listed, log)
            rounds = *extra, "--schedule-rounds", "2"
            _, turned = self.run_training("skins_rounds", *rounds, "--save-every-steps", "3", "--save-state", epochs=3)
            for epoch in range(3):
                rows = turned[8 * epoch:8 * epoch + 8]
                self.assertEqual([r[0][1:] == (384, 384) for r in rows], ([False] * 3 + [True]) * 2)
                self.assertEqual(sorted(r[3][1] for r in rows), list(range(1, 9)))
            state = str(self.root / "skins_rounds" / "moss_lora-step00000015-state")
            _, part = self.run_training("skins_rounds_again", *rounds, "--resume", state, epochs=3)
            self.assertEqual(part, turned[15:])
            with self.assertRaises(ValueError):
                self.run_training("skins_rounds_other", *extra, "--resume", state, epochs=3)
            with self.assertRaises(ValueError):
                self.run_training("skins_other", *extra[:2], "--resume", str(full / "moss_lora-step00000015-state"), epochs=3)

    def rates(self, name, *extra, **kw):
        """Run, and list the learning rate of every optimizer step."""
        seen, step = [], torch.optim.AdamW.step

        def record(optimizer, *args, **kwargs):
            seen.append(optimizer.param_groups[0]["lr"])
            return step(optimizer, *args, **kwargs)

        with patch.object(torch.optim.AdamW, "step", record):
            return *self.run_training(name, *extra, **kw), seen

    def test_lr_fall(self):
        extra = "--schedule", "256:3,320:1", "--schedule-rounds", "3", "--save-every-steps", "10"
        flat, flat_log, rates = self.rates("lr_flat", *extra, epochs=2)
        self.assertEqual(set(rates), {.05})
        fall = *extra, "--lr-fall-rounds", "3"
        full, log, rates = self.rates("lr_fall", *fall, epochs=2)
        self.assertEqual(log, flat_log)
        self.assertNotEqual(self.weights(full / "moss_lora.safetensors"), self.weights(flat / "moss_lora.safetensors"))
        from rs_moss.schedule import Plan
        plan = Plan("256:3,320:1", 2, 42, rounds=3)
        plan.arrange({str(i): (REPEATS, (9, 9)) for i in range(IMAGES)})
        steps, ends = zip(*plan.rates(3))
        self.assertEqual(steps, (1, .75, .5, .25))
        self.assertEqual(rates, [.05 * f for f, a, b in zip(steps, (0, *ends), ends) for _ in range(a, b)])
        # The first state comes from the run at a constant rate: the fall may be decided on the way.
        for source, step in ((flat, 10), (full, 20)):
            again, rest, seen = self.rates(f"lr_again{step}", *fall, "--resume", str(source / f"moss_lora-step{step:08d}-state"), epochs=2)
            self.assertEqual((rest, seen), (log[step:], rates[step:]))
            self.assertEqual(self.weights(again / "moss_lora.safetensors"), self.weights(full / "moss_lora.safetensors"))
        # A falling run that goes on for another epoch returns to the full rate, from its first step.
        state = str(full / "moss_lora-step00000020-state")
        self.assertEqual(self.rates("lr_longer", *fall, "--resume", state, epochs=3)[2][0], .05)

    def test_stop_every_rounds(self):
        """Short epochs: stop when every 2nd round ends and resume from there. The same images, draws, rates and weights."""
        extra = "--schedule", "256:3,320:1", "--schedule-rounds", "3", "--lr-fall-rounds", "3"
        with patch("rs_moss.midrun.shutil.rmtree"):
            full, log, rates = self.rates("short_full", *extra, "--save-every-steps", "1", epochs=2)
        from rs_moss.schedule import Plan
        plan = Plan("256:3,320:1", 2, 42, rounds=3)
        plan.arrange({str(i): (REPEATS, (9, 9)) for i in range(IMAGES)})
        stops = plan.stops(2)
        self.assertEqual([k for _, k in stops], [2, 4])  # 6 rounds: stops after rounds 2 and 4, the end is no stop
        self.assertEqual(stops[1][0], len(plan) + plan.ends(1)[0])
        import contextlib, io
        from rs_moss import segments
        self.assertFalse((full / segments.DONE).exists())  # Only runs of short epochs say they finished the chain
        got, seen, state = [], [], ()
        for n in range(len(stops) + 1):
            printed = io.StringIO()
            with contextlib.redirect_stdout(printed):
                folder, part, lrs = self.rates(f"short{n}", *extra, "--stop-every-rounds", "2", *state, "--save-every-steps", "5",
                                               epochs=2)
            got, seen = got + part, seen + lrs
            if n == len(stops):
                self.assertFalse((folder / "stopped.json").exists())
                self.assertFalse((folder / segments.PLANNED).exists())
                self.assertEqual(json.loads((folder / segments.DONE).read_text())["lora"], str(folder / segments.FINAL))
                break
            self.assertFalse((folder / segments.DONE).exists())
            self.assertIn(segments.MARK, printed.getvalue())  # What segments reads in the log when stopped.json is lost
            stopped = json.loads((folder / "stopped.json").read_text())
            step = stopped["step"]
            self.assertEqual(((step, stopped["rounds"]), stopped["of"], len(got)), (stops[n], 6, step))
            self.assertEqual(json.loads((folder / segments.PLANNED).read_text()),
                             dict(step=step, rounds=stopped["rounds"], of=6, stops=[list(s) for s in stops]))
            # Only the state of the stop is left in the folder, and it is the one named. stopped.json was written whole.
            self.assertEqual([p.name for p in folder.glob("*-state*")], [f"moss_lora-step{step:08d}-state"])
            self.assertFalse((folder / "stopped.json.partial").exists())
            self.assertEqual(Path(stopped["state"]), folder / f"moss_lora-step{step:08d}-state")
            self.assertEqual(self.weights(stopped["lora"]), self.weights(full / f"moss_lora-step{step:08d}.safetensors"))
            state = "--resume", stopped["state"], "--short-epoch", str(n + 2)  # As rs_moss.segments hands it out
        self.assertEqual((got, seen), (log, rates))
        self.assertEqual(self.weights(folder / "moss_lora.safetensors"), self.weights(full / "moss_lora.safetensors"))
        # The deal of the schedule depends on the seed: another one would train other images in the rest of the run.
        first = json.loads((self.root / "short0" / "stopped.json").read_text())["state"]
        with self.assertRaisesRegex(ValueError, "--seed"):
            self.run_training("short_seed", *extra, "--stop-every-rounds", "2", "--seed", "7", "--resume", first, epochs=2)
        # A label that names another short epoch than the state leads to is refused before anything trains: from the
        # first stop, the next run trains short epoch 2, not 1 (else every later label would be one off).
        with self.assertRaisesRegex(ValueError, "would train short epoch 2"):
            self.run_training("short_label", *extra, "--stop-every-rounds", "2", "--short-epoch", "1", "--resume", first, epochs=2)
        self.assertEqual(list((self.root / "short_label").glob("*.safetensors")), [])
        # sd-scripts returns without a step when it finds no images: that is no end of the training.
        empty = self.root / "empty"
        empty.mkdir()
        nothing = self.root / "nothing.toml"
        nothing.write_text(self.data.read_text().replace(str(self.root / "images"), str(empty)))
        with self.assertRaisesRegex(SystemExit, "not marked as finished"):
            self.run_training("short_nothing", *extra, "--stop-every-rounds", "2", "--dataset", str(nothing), epochs=2)
        self.assertFalse((self.root / "short_nothing" / segments.DONE).exists())
        # Rounds that end at the same step as the epoch: the stop at the epoch's last step resumes into the next epoch.
        both = "--schedule", "256:1", "--schedule-rounds", "2"
        whole, log, _ = self.rates("short_epoch_full", *both, epochs=2)
        first, part, _ = self.rates("short_epoch_a", *both, "--stop-every-rounds", "2", epochs=2)
        stopped = json.loads((first / "stopped.json").read_text())
        self.assertEqual((stopped["step"], stopped["rounds"]), (IMAGES * REPEATS, 2))
        second, rest, _ = self.rates("short_epoch_b", *both, "--stop-every-rounds", "2", "--resume", stopped["state"], epochs=2)
        self.assertEqual(part + rest, log)
        self.assertEqual(self.weights(second / "moss_lora.safetensors"), self.weights(whole / "moss_lora.safetensors"))
        with self.assertRaises(SystemExit):
            self.run_training("short_bad", *both, "--stop-every-rounds", "4", epochs=2)

    def test_focus(self):
        """Every item carries its own mask, flipped and resized like its picture, also after a resume."""
        import moss_image_train_network as mt

        folder = self.root / "focus"
        folder.mkdir()
        table = {}
        for i in range(0, IMAGES, 2):  # The mask is the picture itself, so that a mix-up shows.
            source = self.root / "images" / f"{i}.png"
            with Image.open(source) as image:
                image.convert("L").save(folder / f"{i}.png")
            table[str(source)] = f"{i}.png"
        (folder / "focus.json").write_text(json.dumps(table))
        seen, toy = [], mt.MossImageNetworkTrainer

        class Watch(toy):
            def process_batch(self, batch, *args, **kwargs):
                marked = batch.get("focus")
                seen.append(marked is not None)
                if marked is not None:
                    grey = ((batch["images"][0] + 1) / 2 * torch.tensor([.299, .587, .114])[:, None, None]).sum(0)
                    grey = grey.unfold(0, 16, 16).unfold(1, 16, 16).mean((2, 3))
                    if marked.shape != (2, *grey.shape) or ((128 * marked[0] + 127 * marked[1]) / 255 - grey).abs().max() > .05:
                        raise RuntimeError("the mask belongs to another picture")
                return super().process_batch(batch, *args, **kwargs)

        extra = "--schedule", "256:3,320:1", "--save-every-steps", "5"
        plain, log = self.run_training("focus_off", *extra)
        with patch.object(mt, "MossImageNetworkTrainer", Watch):
            full, got = self.run_training("focus_on", *extra, "--focus", str(folder))
            self.assertEqual(got, log)
            self.assertEqual((len(seen), sum(seen)), (3 * IMAGES * REPEATS, 3 * REPEATS * len(table)))
            state = str(sorted(full.glob("*-state"))[0])
            again, _ = self.run_training("focus_again", *extra, "--focus", str(folder), "--resume", state)
            self.assertEqual(self.weights(again / "moss_lora.safetensors"), self.weights(full / "moss_lora.safetensors"))
            for name, bad in (("focus_none", []), ("focus_two", ["--focus", str(folder), "--focus-lines", "4"])):
                with self.assertRaises(ValueError):
                    self.run_training(name, *extra, *bad, "--resume", state)
        (folder / "focus.json").write_text(json.dumps({"/moved/0.png": "0.png"}))
        with self.assertRaises(ValueError):
            self.run_training("focus_moved", *extra, "--focus", str(folder))

    def test_gradient_log(self):
        """grad.jsonl holds every step once, also after a resume, and watching changes no weight."""
        import moss_image_train_network as mt
        from rs_moss import gradlog

        levels, norms, clip, toy = [], [], torch.nn.utils.clip_grad_norm_, mt.MossImageNetworkTrainer

        class Watch(toy):
            """The toy has its own forward pass. Call the step of the real one that the log listens to."""
            def get_noise_pred_and_target(self, args, accelerator, scheduler, latents, batch):
                levels.append(len(levels) % 7 / 7)
                return None, None, torch.tensor([1000 * levels[-1]]), None

            def process_batch(self, batch, text_encoders, unet, network, *rest, **kw):
                batch.update({"focus": torch.ones(1)} if len(levels) % 2 else {})
                self.get_noise_pred_and_target(None, None, None, batch["images"], batch)
                return super().process_batch(batch, text_encoders, unet, network, *rest, **kw)

        def seen(parameters, *args, **kw):
            parameters = [p for p in parameters if p.grad is not None]
            norms.append(float(sum(p.grad.double().square().sum() for p in parameters) ** .5))
            return clip(parameters, *args, **kw)

        watch = patch.object(mt, "MossImageNetworkTrainer", Watch)
        with watch, patch.object(torch.nn.utils, "clip_grad_norm_", seen), patch.object(gradlog, "EVERY", 5):
            full, log = self.run_training("graded", "--save-every-steps", "20")
        rows = [json.loads(line) for line in (full / "grad.jsonl").read_text().splitlines()]
        self.assertEqual([r["step"] for r in rows], list(range(1, 3 * IMAGES * REPEATS + 1)))
        self.assertEqual(len(norms), len(rows))
        for k, (r, norm, level) in enumerate(zip(rows, norms, levels)):
            self.assertAlmostEqual(r["norm"] / norm, 1, places=4)
            self.assertAlmostEqual(r["noise"], level, places=3)
            self.assertEqual((r["limit"], r["marked"]), (1, k % 2 == 1))
        self.assertEqual(log, self.full_log)
        with watch, patch.object(gradlog.Log, "watch", lambda *a: None):
            blind, _ = self.run_training("ungraded", "--save-every-steps", "20")
        self.assertFalse((blind / "grad.jsonl").exists())
        self.assertEqual(self.weights(blind / "moss_lora.safetensors"), self.weights(full / "moss_lora.safetensors"))
        with watch:
            again, _ = self.run_training("graded_again", "--resume", str(full / "moss_lora-step00000020-state"))
        rest = [json.loads(line) for line in (again / "grad.jsonl").read_text().splitlines()]
        self.assertEqual([(r["step"], r["norm"]) for r in rest], [(r["step"], r["norm"]) for r in rows[20:]])

    def test_even_noise(self):
        """Every step is trained at the place its own item has in the plan, also after a resume. Pictures, order and noise stay."""
        import moss_image_train_network as mt
        from rs_moss import schedule

        drawn, places, toy, level, index = [], [], mt.MossImageNetworkTrainer, schedule.Plan.level, schedule.Plan.index
        asked, handed = [], []  # (epoch, item) whose place was taken, and of the item then fetched.

        class Watch(toy):
            """The toy has its own forward pass. Draw the level where the real trainer does, with its arguments."""
            def get_noise_pred_and_target(self, args, accelerator, scheduler, latents, batch):
                u = mt.flux_train_utils.compute_density_for_timestep_sampling(
                    weighting_scheme=self.args.weighting_scheme, batch_size=1, logit_mean=self.args.logit_mean,
                    logit_std=self.args.logit_std, mode_scale=self.args.mode_scale)
                drawn.append(float(u))
                return None, None, 1000 * (1 - u), None

            def process_batch(self, batch, text_encoders, unet, network, *rest, **kw):
                self.get_noise_pred_and_target(None, None, None, batch["images"], batch)
                return super().process_batch(batch, text_encoders, unet, network, *rest, **kw)

            def train(self, args):
                self.args = args
                super().train(args)

        def seen(plan, epoch, item):
            asked.append((epoch, item))
            places.append(level(plan, epoch, item))
            return places[-1]

        def handing(plan, epoch, item):
            handed.append((epoch, item))
            return index(plan, epoch, item)

        def run(name, *extra):
            for kept in (drawn, places, asked, handed):
                kept.clear()
            folder, log = self.run_training(name, "--schedule", "256:3,320:1", "--noise-levels", "pretrain", *extra)
            return folder, log, list(drawn), list(places), list(asked), list(handed)

        size = IMAGES * REPEATS
        with patch.object(mt, "MossImageNetworkTrainer", Watch), patch.object(schedule.Plan, "level", seen), \
                patch.object(schedule.Plan, "index", handing), patch("rs_moss.midrun.shutil.rmtree"):
            plain, log, stock, none, _, _ = run("even_off", "--save-every-steps", "5")
            full, got, used, planned, took, fetched = run("even_on", "--even-noise", "--save-every-steps", "5")
            self.assertEqual((got, none, len(planned), len(used)), (log, [], 3 * size, 3 * size))
            # The place of a step is the one of the item fetched for it, in its epoch.
            self.assertEqual(took, fetched)
            self.assertEqual([e for e, _ in fetched], [k // size for k in range(3 * size)])
            for epoch in range(3):
                self.assertEqual(sorted(i for e, i in fetched if e == epoch), list(range(size)))
            mean, std = train.PRETRAIN
            wanted = torch.sigmoid(mean + std * torch.special.ndtri(torch.tensor(planned, dtype=torch.float64))).float().tolist()
            self.assertEqual(used, wanted)
            self.assertTrue(all(abs(a - b) > 1e-4 for a, b in zip(used, stock)))
            # Each epoch covers the range: at most one part in seven holds three steps, and none is empty. This holds
            # for every start of the lattice; 14 draws of their own meet it about one time in six.
            for epoch in range(3):
                parts = sorted(int(7 * p) for p in planned[epoch * size:(epoch + 1) * size])
                self.assertLessEqual(max(parts.count(k) for k in range(7)), 3)
                self.assertGreaterEqual(min(parts.count(k) for k in range(7)), 1)
            for step in (5, 15, 30):
                state = str(full / f"moss_lora-step{step:08d}-state")
                _, rest, again, _, took, fetched = run(f"even_again{step}", "--even-noise", "--resume", state)
                self.assertEqual((rest, again), (log[step:], used[step:]))
                self.assertEqual(took, fetched)
                self.assertEqual([e for e, _ in fetched], [k // size for k in range(step, 3 * size)])
            with self.assertRaisesRegex(ValueError, "even-noise"):
                run("even_mixed1", "--resume", state)
            with self.assertRaisesRegex(ValueError, "even-noise"):
                run("even_mixed2", "--even-noise", "--resume", str(plain / "moss_lora-step00000015-state"))
            # The places depend on the seed: another one would train the rest of the run at other levels.
            with self.assertRaisesRegex(ValueError, "--seed"):
                run("even_seed", "--even-noise", "--seed", "7", "--resume", state)
            # An epoch-end state without its data position comes from a trainer that drew every level by itself.
            bare = self.root / "even_bare"
            shutil.copytree(state, bare)
            (bare / "data_position.json").unlink()
            (bare / "train_state.json").write_text(json.dumps({"current_epoch": 1, "current_step": size}))
            with self.assertRaisesRegex(SystemExit, "data_position"):
                run("even_bare_run", "--even-noise", "--resume", str(bare))

    def test_code_first(self):
        """The real text caching and fetching of sd-scripts use the new order, renew old caches and leave files alone."""
        import library.strategy_base as base
        from library.strategy_moss_image import MossImageTextEncoderOutputsCachingStrategy as Strategy
        import moss_image_train_network as mt

        images = self.root / "coded"
        images.mkdir()
        written = ["artist, ann, 003393, 1girl, hat", "ann, 1girl, hat", "artist,bob (x),hat,068001_c", "cat"]
        wanted = ["artist, 003393, ann, 1girl, hat", "ann, 1girl, hat", "artist,068001_c,bob (x),hat", "cat"]
        for i, text in enumerate(written):
            Image.new("RGB", (64, 64), (60 * i,) * 3).save(images / f"{i}.png")
            (images / f"{i}.txt").write_text(text)
        data = self.root / "coded.toml"
        data.write_text(self.data.read_text().replace(str(self.root / "images"), str(images)).replace("shuffle_caption = true", ""))
        encoded, fetched, toy = [], [], mt.MossImageNetworkTrainer

        class Tokens(base.TokenizeStrategy):
            def tokenize(self, text):
                return [text] if isinstance(text, str) else list(text)

        class Encode(base.TextEncodingStrategy):
            def encode_tokens(self, tokenizer, models, tokens):
                encoded.extend(filter(None, tokens))
                lengths = [len(t) + 1 for t in tokens]
                out, mask = torch.zeros(len(tokens), max(lengths), 2), torch.zeros(len(tokens), max(lengths), dtype=torch.int32)
                for k, t in enumerate(tokens):
                    out[k, :len(t), 0] = torch.tensor([float(ord(c)) for c in t])
                    mask[k, :lengths[k]] = 1
                return out, mask

        class Watch(toy):
            def assert_extra_args(self, args, group, validation):
                super().assert_extra_args(args, group, validation)
                machine = types.SimpleNamespace(num_processes=1, process_index=0)
                with (patch.object(base.TokenizeStrategy, "_strategy", Tokens()), patch.object(base.TextEncodingStrategy, "_strategy", Encode()),
                      patch.object(base.TextEncoderOutputsCachingStrategy, "_strategy", Strategy(True, 1, False))):
                    for d in group.datasets:
                        d.new_cache_text_encoder_outputs([None], machine)
                        kept = d.text_encoder_output_caching_strategy
                        d.text_encoder_output_caching_strategy = base.TextEncoderOutputsCachingStrategy.get_strategy()
                        for i in range(len(d)):
                            item = d[i]
                            letters = item["text_encoder_outputs_list"][0][0, :, 0].int().tolist()
                            fetched.append((item["captions"][0], "".join(map(chr, filter(None, letters)))))
                        d.text_encoder_output_caching_strategy = kept
                        for info in d.image_data.values():
                            info.text_encoder_outputs_npz = None

        def run(name, *extra):
            encoded.clear(), fetched.clear()
            full, _ = self.run_training(name, *extra, epochs=2)
            return full, sorted(encoded), {c for c, _ in fetched}, all(c == text for c, text in fetched)

        both = patch.object(mt, "MossImageNetworkTrainer", Watch), patch.object(type(self), "data", data)
        with both[0], both[1]:
            state = "--save-every-steps", "3"
            plain, sent, used, same = run("coded_off", *state)
            self.assertEqual((sent, used, same), (sorted(written), set(written), True))
            full, sent, used, same = run("coded_on", "--code-first", *state)
            self.assertEqual((sent, used, same), (sorted(set(wanted) - set(written)), set(wanted), True))  # Only what changed is encoded again.
            _, sent, used, _ = run("coded_again", "--code-first", "--resume", str(full / "moss_lora-step00000012-state"))
            self.assertEqual((sent, used), ([], set(wanted)))
            for name, source, extra in (("coded_mixed1", plain, ["--code-first"]), ("coded_mixed2", full, [])):
                with self.assertRaisesRegex(ValueError, "code-first"):
                    run(name, *extra, "--resume", str(source / "moss_lora-step00000012-state"))
            _, sent, used, _ = run("coded_back")
            self.assertEqual((len(sent), used), (2, set(written)))  # Nothing stays switched on.
        self.assertEqual([(images / f"{i}.txt").read_text() for i in range(4)], written)
        with self.assertRaisesRegex(ValueError, "no caption"):
            self.run_training("coded_none", "--code-first")
        from contextlib import ExitStack
        from library.dataset import BaseDataset
        from rs_moss import captions

        subset = types.SimpleNamespace(enable_multiline_caption=False, enable_wildcard=False, caption_prefix="best,", caption_suffix=None,
                                       secondary_separator=None)
        with ExitStack() as stack:
            captions.install(stack)
            self.assertEqual(BaseDataset.process_caption_candidates_for_cache(types.SimpleNamespace(replacements={}), subset, written[0]),
                             ["best, " + wanted[0]])

    def test_tune_sample(self):
        """sd-scripts accepts the small dataset that tune.py writes, and buckets it like the full one."""
        import tomllib

        from library.config_util import BlueprintGenerator, ConfigSanitizer, generate_dataset_group_by_blueprint
        from rs_moss.schedule import expand, parse
        import tune

        folder = self.root / "sample 폴더"
        folder.mkdir()
        source = self.root / "sample.toml"
        text = self.data.read_text().replace("[[datasets.subsets]]", """[[datasets.subsets]]
alpha_mask = true
keep_tokens = 1
custom_attributes = { a = 1 }""", 1)
        source.write_text(text)
        images, _ = tune.scan(source)
        count = tune.sample(images, 256, folder)
        spec = expand(tomllib.loads((folder / "custom.toml").read_text()), parse("256:1,320:1"))
        import argparse
        generator = BlueprintGenerator(ConfigSanitizer(True, True, False, True))
        blueprint = generator.generate(spec, argparse.Namespace())
        group, _ = generate_dataset_group_by_blueprint(blueprint.dataset_group)
        self.assertEqual([len(d) for d in group.datasets], [count, count])
        self.assertTrue(all(s.alpha_mask and s.keep_tokens == 1 for d in group.datasets for s in d.subsets))

    def test_background(self):
        from contextlib import ExitStack
        from library import caching, utils
        from rs_moss import background

        original = utils.load_image
        self.assertIs(caching.load_image, original)
        with ExitStack() as stack:
            background.install(stack, "white")
            self.assertIsNot(utils.load_image, original)
            self.assertIs(caching.load_image, utils.load_image)
        self.assertIs(caching.load_image, original)

    def test_crop_in_real_model(self):
        """A window gets the same positions, noisy input and target as that part of the whole image."""
        from library import moss_image_models as models
        from rs_moss.window import Windows

        rope = models.MossImageRoPE(128, 10000.0)
        lens = torch.tensor([7])
        height, width, side = 20, 28, 16
        whole = rope(height, width, 9, lens)
        windows = Windows(side * 16, 1.0)
        latents = torch.arange(height * width).view(1, 1, height, width)
        with windows.attach(rope):
            for _ in range(20):
                part = windows.pick(latents)
                self.assertEqual(part.shape[-2:], (13, 18))  # 20x28 at the area of 16x16
                got = rope(*part.shape[-2:], 9, lens)
                self.assertTrue(torch.equal(got[:, :part.numel()], whole[:, part.flatten()]))
                self.assertTrue(torch.equal(got[:, part.numel():], whole[:, height * width:]))
                self.assertTrue(got.is_contiguous() and part.is_contiguous())
        self.assertTrue(torch.equal(rope(height, width, 9, lens), whole))

    def test_changed_dataset(self):
        state = self.full / "moss_lora-step00000036-state"
        path = state / "data_position.json"
        original = path.read_text()
        self.addCleanup(path.write_text, original)
        path.write_text(json.dumps(dict(json.loads(original), items=IMAGES * REPEATS + 1)))
        with self.assertRaises(ValueError):
            self.run_training("changed", "--resume", str(state))


if __name__ == "__main__":
    unittest.main(argv=[sys.argv[0], *REST])
