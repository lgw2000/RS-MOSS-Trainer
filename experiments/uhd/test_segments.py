"""Which run train.sh starts next with --stop-every-rounds."""
import json
from pathlib import Path
import tempfile
import unittest

from rs_moss import segments


class SegmentTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.runs, self.logs = Path(tmp.name) / "runs", Path(tmp.name) / "logs"
        self.runs.mkdir()
        self.logs.mkdir()

    def run_folder(self, label, states=(), stopped=None, final=False, done=None):
        folder = self.runs / label
        folder.mkdir()
        (self.logs / f"{label}.log").write_text("")
        for step in states:
            (folder / f"moss_lora-step{step:08d}-state").mkdir()
            (folder / f"moss_lora-step{step:08d}-state" / "train_state.json").write_text("{}")
        if stopped:
            (folder / "stopped.json").write_text(json.dumps(dict(step=stopped, state=str(folder / f"moss_lora-step{stopped:08d}-state"))))
        if final:
            (folder / segments.FINAL).write_text("")
        if final if done is None else done:  # train.py writes it once the training has ended
            (folder / segments.DONE).write_text("{}")
        return folder

    def next(self):
        return segments.following(self.runs, self.logs, "style1")

    def test_chain(self):
        self.assertEqual(self.next(), ("style1", None))
        a = self.run_folder("style1", (3000, 3338), stopped=3338)
        self.assertEqual(self.next(), ("style1_e02", a / "moss_lora-step00003338-state"))
        b = self.run_folder("style1_e02", (6677,), stopped=6677)
        self.assertEqual(self.next(), ("style1_e03", b / "moss_lora-step00006677-state"))

    def test_cut_off(self):
        a = self.run_folder("style1", (3338,), stopped=3338)
        # Cut off after an hourly save: the next try continues from it, under a letter.
        b = self.run_folder("style1_e02", (4000, 5000))
        self.assertEqual(self.next(), ("style1_e02b", b / "moss_lora-step00005000-state"))
        # Cut off before any save, or before its folder was made: the same place again.
        self.run_folder("style1_e02b")
        (self.logs / "style1_e02c.log").write_text("")
        self.assertEqual(self.next(), ("style1_e02d", b / "moss_lora-step00005000-state"))
        (b / "moss_lora-step00006000-state.partial").mkdir()  # Incomplete states do not count
        self.assertEqual(self.next()[1], b / "moss_lora-step00005000-state")
        d = self.run_folder("style1_e02d", (6677,), stopped=6677)
        self.assertEqual(self.next(), ("style1_e03", d / "moss_lora-step00006677-state"))
        self.assertEqual(a.name, "style1")

    def test_first_run_cut_off(self):
        self.run_folder("style1")
        self.assertEqual(self.next(), ("style1_e01b", None))
        b = self.run_folder("style1_e01b", (1000,))
        self.assertEqual(self.next(), ("style1_e01c", b / "moss_lora-step00001000-state"))

    def test_finished(self):
        self.run_folder("style1", (3338,), stopped=3338)
        self.run_folder("style1_e02", final=True)
        with self.assertRaises(segments.Finished):
            self.next()
        self.assertEqual(segments.main(["", str(self.runs), "style1", str(self.logs)]), 3)

    def test_final_lora_alone_is_not_the_end(self):
        # sd-scripts saves the end state, then the LoRA; cut off before finished.json, the run goes on from its newest state.
        self.run_folder("style1", (3338,), stopped=3338)
        b = self.run_folder("style1_e02", (6000, 6677), final=True, done=False)
        self.assertEqual(self.next(), ("style1_e02b", b / "moss_lora-step00006677-state"))

    def test_missing_state(self):
        a = self.run_folder("style1", (3338,), stopped=3338)
        (a / "moss_lora-step00003338-state" / "train_state.json").unlink()
        with self.assertRaises(RuntimeError):
            self.next()
        self.assertEqual(segments.main(["", str(self.runs), "style1", str(self.logs)]), 1)

    def test_old_stop_states_may_go(self):
        # The user lets the state of an older stop go to free disk: the chain goes on from the newest one.
        import shutil
        a = self.run_folder("style1", (3338,), stopped=3338)
        b = self.run_folder("style1_e02", (6677,), stopped=6677)
        shutil.rmtree(a / "moss_lora-step00003338-state")
        self.assertEqual(self.next(), ("style1_e03", b / "moss_lora-step00006677-state"))
        c = self.run_folder("style1_e03", (8000,))  # Cut off after an hourly save
        shutil.rmtree(b / "moss_lora-step00006677-state")
        self.assertEqual(self.next(), ("style1_e03b", c / "moss_lora-step00008000-state"))

    def test_lost_runs_are_refused(self):
        # A run that stopped is where the chain goes on from. Without it the next run would train a short epoch again.
        import shutil
        self.run_folder("style1", (3338,), stopped=3338)
        b = self.run_folder("style1_e02", (6677,), stopped=6677)
        (self.logs / "style1_e02.log").write_text(f"...\n{segments.MARK} 6677. Saved: stopped.json\n")
        shutil.rmtree(b)
        with self.assertRaisesRegex(RuntimeError, "style1_e02 stopped"):
            self.next()
        self.assertEqual(segments.main(["", str(self.runs), "style1", str(self.logs)]), 1)
        # stopped.json gone from an older run while later ones exist
        b = self.run_folder("style1_e02", (6677,), stopped=6677)
        (self.logs / "style1_e02.log").write_text("")
        self.run_folder("style1_e03", (10016,), stopped=10016)
        (b / "stopped.json").unlink()
        with self.assertRaisesRegex(RuntimeError, "short epoch 3 has runs"):
            self.next()
        # A letter missing in the middle
        (b / "stopped.json").write_text(json.dumps(dict(step=6677, state=str(b / "moss_lora-step00006677-state"))))
        self.run_folder("style1_e03c")
        with self.assertRaisesRegex(RuntimeError, "missing before style1_e03c"):
            self.next()

    def test_taken(self):
        self.run_folder("style1_e02")
        (self.logs / "style1_e01b.log").write_text("")
        (self.logs / "style10.log").write_text("")  # Other names
        (self.logs / "style1b.log").write_text("")
        (self.runs / "style1d").mkdir()
        (self.runs / "style1.train.sh").write_text("")
        self.assertEqual(sorted(p.name for p in segments.taken(self.runs, self.logs, "style1")),
                         ["style1_e01b.log", "style1_e02", "style1_e02.log"])
        self.assertEqual(segments.taken(self.runs / "none", self.logs / "none", "style1"), [])

    def test_a_lost_first_short_epoch_is_refused(self):
        # Every run of short epoch 1 gone, later ones there: training short epoch 1 again would throw them away.
        import shutil
        a = self.run_folder("style1", (3338,), stopped=3338)
        self.run_folder("style1_e02", (6677,), stopped=6677)
        shutil.rmtree(a)
        (self.logs / "style1.log").unlink()
        with self.assertRaisesRegex(RuntimeError, "Every run of short epoch 1 is missing"):
            self.next()

    def test_the_chain_remembers_its_stops(self):
        # The logs live with the code. With them lost too, the record on the volume still notices a lost run.
        import shutil
        self.run_folder("style1", (3338,), stopped=3338)
        b = self.run_folder("style1_e02", (6677,), stopped=6677)
        self.assertEqual(self.next()[0], "style1_e03")
        record = json.loads((self.runs / "style1.chain.json").read_text())
        self.assertEqual(record, dict(stopped={"style1": 3338, "style1_e02": 6677}))
        shutil.rmtree(b)
        shutil.rmtree(self.logs)
        self.logs.mkdir()
        with self.assertRaisesRegex(RuntimeError, "style1_e02 stopped at step 6677"):
            self.next()
        (self.runs / "style1.chain.json").write_text("not json")
        with self.assertRaisesRegex(RuntimeError, "cannot be read"):
            self.next()

    def test_a_stop_saved_without_stopped_json(self):
        # Ended after the stop's state and LoRA were saved, before stopped.json: still a stop, written now.
        self.run_folder("style1", (3338,), stopped=3338)
        b = self.run_folder("style1_e02", (6000, 6677))
        (b / segments.PLANNED).write_text(json.dumps(dict(step=6677, rounds=4, of=20)))
        self.assertEqual(self.next(), ("style1_e02b", b / "moss_lora-step00006677-state"))  # The stop's LoRA is not there
        (b / "moss_lora-step00006677.safetensors").write_text("")
        self.assertEqual(self.next(), ("style1_e03", b / "moss_lora-step00006677-state"))
        stopped = json.loads((b / "stopped.json").read_text())
        self.assertEqual((stopped["step"], stopped["rounds"], Path(stopped["lora"]).name),
                         (6677, 4, "moss_lora-step00006677.safetensors"))
        c = self.run_folder("style1_e03", (8000,))  # Its newest state is not the planned stop: cut off
        (c / segments.PLANNED).write_text(json.dumps(dict(step=10016, rounds=6, of=20)))
        self.assertEqual(self.next(), ("style1_e03b", c / "moss_lora-step00008000-state"))

    def test_not_enough_disk_for_the_next_run(self):
        import contextlib, io
        self.run_folder("style1", (3338,), stopped=3338)
        err = io.StringIO()
        with contextlib.redirect_stderr(err), contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(segments.main(["", str(self.runs), "style1", str(self.logs), "1e15"]), 1)
            self.assertEqual(segments.main(["", str(self.runs), "style1", str(self.logs), "1000"]), 0)
        self.assertIn("GB free", err.getvalue())
        self.assertFalse((self.runs / "style1_e02").exists())

    def test_a_run_that_died_before_its_folder(self):
        # A log and no folder, and no stop in the log: it died early, and the next try starts from the same place.
        a = self.run_folder("style1", (3338,), stopped=3338)
        (self.logs / "style1_e02.log").write_text("Traceback: out of memory\n")
        self.assertEqual(self.next(), ("style1_e02b", a / "moss_lora-step00003338-state"))

    def test_printed_for_the_shell(self):
        import contextlib, io, shlex
        self.run_folder("style1", (3338,), stopped=3338)
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            self.assertEqual(segments.main(["", str(self.runs), "style1", str(self.logs)]), 0)
        label, flag, state = shlex.split(out.getvalue())
        self.assertEqual((label, flag, Path(state).name), ("style1_e02", "--resume", "moss_lora-step00003338-state"))


if __name__ == "__main__":
    unittest.main()
