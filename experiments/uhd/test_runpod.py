"""CPU-only checks for the fork's rank, accumulation and dataset options."""

import io
import importlib.util
import json
import subprocess
import sys
import tempfile
import tomllib
import unittest
from contextlib import redirect_stderr
from pathlib import Path

import train

HAS_TORCH = importlib.util.find_spec("torch") is not None

PATHS = ("dit", "text-encoder", "vae", "dataset", "output")


def options(*extra):
    return train.options([*(f"--{key}=example" for key in PATHS), *extra])


def value(cmd, flag):
    return cmd[cmd.index(flag) + 1]


class TestRunpodOptions(unittest.TestCase):
    def test_defaults_match_author(self):
        cmd = train.command(options())
        self.assertEqual(value(cmd, "--network_dim"), "32")
        self.assertEqual(value(cmd, "--network_alpha"), "32")
        self.assertEqual(value(cmd, "--gradient_accumulation_steps"), "1")
        self.assertNotIn("--save_every_n_steps", cmd)

    def test_rank_512(self):
        cmd = train.command(options("--rank", "512", "--grad-accum", "4", "--save-every-n-steps", "500"))
        self.assertEqual(value(cmd, "--network_dim"), "512")
        self.assertEqual(value(cmd, "--network_alpha"), "512")
        self.assertEqual(value(cmd, "--gradient_accumulation_steps"), "4")
        self.assertEqual(value(cmd, "--save_every_n_steps"), "500")

    def test_stock_allows_other_alpha(self):
        cmd = train.command(options("--mode", "stock", "--rank", "512", "--alpha", "256"))
        self.assertEqual(value(cmd, "--network_alpha"), "256")

    def test_rejected(self):
        for flags in (
            ("--rank", "513"),
            ("--rank", "0"),
            ("--rank", "512", "--alpha", "256"),
            ("--alpha", "0"),
            ("--audit", "5", "--grad-accum", "2"),
            ("--audit", "5", "--save-every-n-steps", "10"),
            ("--ada-1k", "--rank", "64"),
            ("--ada-1k", "--grad-accum", "2"),
            ("--step-states",),
            ("--step-states", "--save-state"),
            ("--step-states", "--save-every-n-steps", "100"),
            ("--step-states", "--save-state", "--save-every-n-steps", "100", "--grad-accum", "2"),
            ("--loader-workers", "-1"),
        ):
            with self.subTest(flags=flags), redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                options(*flags)


class TestMakeDataset(unittest.TestCase):
    def test_parent_and_repeats(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name, ext in (("a", ".png"), ("b", ".JPG")):
                (root / "data" / name).mkdir(parents=True)
                (root / "data" / name / ("x" + ext)).touch()
                (root / "data" / name / "x.txt").touch()
            (root / "data" / "empty").mkdir()
            out = root / "set.toml"
            script = Path(__file__).with_name("runpod") / "make_dataset.py"
            subprocess.run(
                [sys.executable, str(script), str(out), str(root / "data" / "a") + ":3", str(root / "data")],
                check=True, capture_output=True,
            )
            spec = tomllib.loads(out.read_text())
            ds = spec["datasets"][0]
            self.assertEqual(ds["resolution"], [3840, 2160])
            self.assertTrue(ds["enable_bucket"] and ds["bucket_no_upscale"])
            got = [(Path(s["image_dir"]).name, s["num_repeats"]) for s in ds["subsets"]]
            self.assertEqual(got, [("a", 3), ("a", 1), ("b", 1)])
            train.dataset_check(out)


class TestCacheWorkersStates(unittest.TestCase):
    def test_author_defaults_kept(self):
        cmd = train.command(options())
        self.assertIn("--cache_latents_to_disk", cmd)
        self.assertIn("--cache_text_encoder_outputs_to_disk", cmd)
        self.assertEqual(value(cmd, "--max_data_loader_n_workers"), "0")
        self.assertNotIn("--persistent_data_loader_workers", cmd)
        self.assertNotIn("--save_last_n_steps_state", cmd)

    def test_text_only_cache_and_workers(self):
        cmd = train.command(options("--no-latent-cache", "--loader-workers", "4"))
        self.assertNotIn("--cache_latents_to_disk", cmd)
        self.assertIn("--cache_text_encoder_outputs_to_disk", cmd)
        self.assertEqual(value(cmd, "--max_data_loader_n_workers"), "4")
        self.assertIn("--persistent_data_loader_workers", cmd)

    def test_step_states(self):
        cmd = train.command(options("--save-state", "--save-every-n-steps", "2500", "--step-states"))
        self.assertEqual(value(cmd, "--save_last_n_steps_state"), "2500")
        self.assertIn("--save_state", cmd)


class TestResume(unittest.TestCase):
    def state(self, root, name, epoch, step):
        folder = Path(root) / name
        folder.mkdir()
        (folder / "train_state.json").write_text(json.dumps({"current_epoch": epoch, "current_step": step}))
        return folder

    def test_step_state_resumes_inside_epoch(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = self.state(tmp, "moss_lora-step00002500-state", 1, 2500)
            self.assertTrue(train.is_step_state(folder))
            self.assertEqual(train.resume_position(folder, 1), (1, 2500))
            cmd = train.command(options("--resume", str(folder)))
            self.assertEqual(value(cmd, "--initial_step"), "2500")
            self.assertIn("--skip_until_initial_step", cmd)
            self.assertNotIn("--initial_epoch", cmd)

    def test_epoch_state_unchanged(self):
        with tempfile.TemporaryDirectory() as tmp:
            for name in ("moss_lora-000001-state", "moss_lora-state"):
                folder = self.state(tmp, name, 1, 70000)
                self.assertFalse(train.is_step_state(folder))
                cmd = train.command(options("--epochs", "2", "--resume", str(folder)))
                self.assertEqual(value(cmd, "--initial_epoch"), "2")
                self.assertNotIn("--skip_until_initial_step", cmd)

    def test_bad_states(self):
        with tempfile.TemporaryDirectory() as tmp:
            beyond = self.state(tmp, "moss_lora-step00000010-state", 2, 10)
            with self.assertRaises(ValueError):
                train.resume_position(beyond, 1)
            last = self.state(tmp, "moss_lora-state", 1, 70000)
            with self.assertRaises(ValueError):
                train.resume_position(last, 1)


@unittest.skipUnless(HAS_TORCH, "needs torch")
class TestEpochOrder(unittest.TestCase):
    def test_resume_skips_the_same_batches(self):
        import torch
        from torch.utils.data import DataLoader, Dataset, RandomSampler
        from rs_moss.epoch_order import epoch_order

        class DatasetGroup(Dataset):
            def __len__(self):
                return 20

            def __getitem__(self, i):
                return i

        def run(resumed=0, skip=0, epochs=2):
            torch.manual_seed(resumed)  # the global stream must not matter
            with epoch_order(42, resumed):
                loader = DataLoader(DatasetGroup(), batch_size=1, shuffle=True, collate_fn=lambda b: b[0])
            seen = []
            for _ in range(epochs):
                it = iter(loader)
                for _ in range(skip):
                    next(it)
                skip = 0
                seen.append(list(it))
            return seen

        first, second = run()
        self.assertEqual(sorted(first), list(range(20)))
        self.assertNotEqual(first, second)
        self.assertEqual(run(resumed=7, skip=7), [first[7:], second])
        self.assertEqual(run(resumed=20, epochs=1), [second])
        outside = DataLoader(DatasetGroup(), shuffle=True)
        self.assertIs(type(outside.sampler), RandomSampler)


if __name__ == "__main__":
    unittest.main()
