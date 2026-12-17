"""CPU-only checks for the fork's rank, accumulation and dataset options."""

import io
import subprocess
import sys
import tempfile
import tomllib
import unittest
from contextlib import redirect_stderr
from pathlib import Path

import train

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


if __name__ == "__main__":
    unittest.main()
