"""Resume bookkeeping. The full check against sd-scripts is check_midrun.py."""
from contextlib import redirect_stderr
import io
import json
from pathlib import Path
import tempfile
import unittest

import train


def args(*extra):
    opts = ["--mode", "stock"]
    for key in ("dit", "text-encoder", "vae", "dataset", "output"):
        opts += ["--" + key, "test"]
    return train.options(opts + list(extra))


class ResumeTests(unittest.TestCase):
    def state(self, epoch, step, **position):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        folder = Path(tmp.name)
        (folder / "train_state.json").write_text(json.dumps(dict(current_epoch=epoch, current_step=step)))
        if position:
            (folder / "data_position.json").write_text(json.dumps(position))
        return folder

    def test_inside_epoch(self):
        folder = self.state(2, 13, items=10, done=3)
        self.assertEqual(train.resume_position(folder, 2), (1, 13))
        cmd = train.command(args("--epochs", "2", "--resume", str(folder)))
        self.assertEqual(cmd[cmd.index("--initial_epoch") + 1], "2")
        # The first epoch counts too.
        self.assertEqual(train.resume_position(self.state(1, 4, items=10, done=4), 1), (0, 4))
        with self.assertRaises(ValueError):
            train.resume_position(folder, 1)
        with self.assertRaises(ValueError):
            train.resume_position(self.state(2, 14, items=10, done=3), 2)

    def test_epoch_end(self):
        for position in ({}, dict(items=10, done=10)):
            folder = self.state(2, 20, **position)
            self.assertEqual(train.resume_position(folder, 3), (2, 20))
            with self.assertRaises(ValueError):
                train.resume_position(folder, 2)
        # States from older versions can only be epoch ends.
        with self.assertRaises(ValueError):
            train.resume_position(self.state(2, 13), 3)

    def test_options(self):
        self.assertIsNone(args().save_every_steps)
        self.assertEqual(train.command(args()), train.command(args("--save-every-steps", "5")))
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            args("--audit", "3", "--save-every-steps", "5")


class SeedTests(unittest.TestCase):
    def test_another_seed_is_refused(self):
        from rs_moss import midrun
        from rs_moss.schedule import Plan
        plan = Plan("256:3,320:1", 2, 42, rounds=3)
        with midrun.tracked(dict(schedule=plan.text, seed=42), plan):
            pass
        with midrun.tracked(dict(schedule=plan.text), plan):  # Saved before the seed was written
            pass
        with self.assertRaisesRegex(ValueError, "--seed 7, not 42"):
            with midrun.tracked(dict(schedule=plan.text, seed=7), plan):
                pass


if __name__ == "__main__":
    unittest.main()
