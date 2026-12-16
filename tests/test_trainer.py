"""CPU-only checks. Run with python -m unittest discover -s tests."""

import io
from contextlib import redirect_stderr
import json
import tempfile
import unittest
from pathlib import Path

import train
from compare import compare
from rs_moss import policy

ROOT = Path(__file__).resolve().parents[1]


def args(mode, *extra):
    opts = ["--mode", mode]
    for key in ("dit", "text-encoder", "vae", "dataset", "output"):
        opts.extend(["--" + key, "test"])
    return train.options(opts + list(extra))


class TrainerTests(unittest.TestCase):
    def test_profile(self):
        reference = train.command(args("stock"))
        self.assertNotIn("--moss_boost", reference)
        self.assertNotIn("--max_train_steps", reference)
        cmd = train.command(args("boost"))
        self.assertEqual(cmd, reference + ["--moss_boost", "--moss_deterministic"])
        self.assertEqual(cmd[cmd.index("--save_every_n_epochs") + 1], "1")

    def test_unavailable_mode(self):
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            args("packed")

    def test_two_resumes(self):
        with tempfile.TemporaryDirectory() as tmp:
            state = Path(tmp) / "train_state.json"
            state.write_text('{"current_epoch":1, "current_step":29}')
            for epoch in (1, 2):
                a = args("boost", "--epochs", str(epoch + 1), "--resume", tmp, "--save-state")
                cmd = train.command(a)
                self.assertEqual(cmd[cmd.index("--initial_epoch") + 1], str(epoch + 1))
                self.assertNotIn("--skip_until_initial_step", cmd)
                _, offset = train.resume_position(a.resume, a.epochs)
                self.assertEqual(offset, 29 * epoch)
                state.write_text(json.dumps(dict(current_epoch=epoch + 1, current_step=29)))
                train.record_cumulative_step(offset, tmp)
            self.assertEqual(train.resume_position(Path(tmp), 4), (3, 87))
            with self.assertRaises(ValueError):
                train.resume_position(Path(tmp), 3)

    def test_invalid_state(self):
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "train_state.json").write_text('{"current_epoch":2, "current_step":13}')
            with self.assertRaises(ValueError):
                train.command(args("boost", "--resume", tmp, "--epochs", "3"))

    def test_dataset(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = Path(tmp) / "dataset.toml"
            example = (ROOT / "examples/dataset.toml").read_text().replace("./data", tmp)
            cfg.write_text(example)
            train.dataset_check(cfg)
            for bad in (
                example.replace("batch_size = 1", "batch_size = 2"),
                example + "\nvalidation_split=0.2",
                "",
            ):
                cfg.write_text(bad)
                with self.assertRaises(ValueError):
                    train.dataset_check(cfg)

    def test_selection(self):
        self.assertEqual(policy.partitions(8, 66, 101376), 3)
        self.assertEqual(policy.partitions(12, 36, 101376), 2)
        for arch, sm, shared in [(7, 30, 101376), (8, 66, 147456), (12, 0, 101376)]:
            with self.assertRaises(policy.Unsupported):
                policy.partitions(arch, sm, shared)
        with self.assertRaises(policy.Unsupported):
            policy.choose(dict(native=[1.0] * 6, portable=[0.995] * 6))

    def test_results_and_corruption(self):
        gpu, mode, pct = "4070tis", "boost", 59.70

        def read(kind):
            return json.loads((ROOT / "benchmarks" / f"{gpu}-{kind}.json").read_text())

        a, b = read("stock"), read(mode)
        result = compare(a, b)
        self.assertEqual(result["saved_percent"], pct)
        self.assertEqual(result["loss_and_norm"], 24)
        for i, key in ((0, "gradients"), (1, "rng"), (4, "output"), (-1, "adam"), (-1, "weights")):
            bad = read(mode)
            bad["steps"][i][key]["sha256"] = "0" * 64
            with self.assertRaises(ValueError):
                compare(a, bad)
        del b["steps"][-1]["weights"]
        with self.assertRaises((ValueError, KeyError)):
            compare(a, b)
