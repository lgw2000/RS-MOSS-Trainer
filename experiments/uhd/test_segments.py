"""Which run train.sh starts next with --stop-every-rounds."""
import contextlib
import io
import json
from pathlib import Path
import shlex
import struct
import tempfile
import unittest

from rs_moss import segments


def lora(path, cut=0):
    """A .safetensors file as the trainer writes it, or one cut off `cut` bytes before its end."""
    header = json.dumps(dict(w=dict(dtype="U8", shape=[4], data_offsets=[0, 4]))).encode()
    data = struct.pack("<Q", len(header)) + header + b"lora"
    path.write_bytes(data[:len(data) - cut])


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
            lora(folder / segments.FINAL)
        if final if done is None else done:  # train.py writes it once the training has ended
            (folder / segments.DONE).write_text("{}")
        return folder

    def next(self):
        return segments.following(self.runs, self.logs, "style1")[:2]

    def hand(self, *argv):
        """What train.sh gets: (exit code, the words it runs run.sh with, what went to stderr)."""
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = segments.main(["", str(self.runs), "style1", str(self.logs), *argv])
        return code, shlex.split(out.getvalue()), err.getvalue()

    def test_chain(self):
        self.assertEqual(self.next(), ("style1", None))
        a = self.run_folder("style1", (3000, 3338), stopped=3338)
        self.assertEqual(self.next(), ("style1_e02", a / "moss_lora-step00003338-state"))
        b = self.run_folder("style1_e02", (6677,), stopped=6677)
        self.assertEqual(self.next(), ("style1_e03", b / "moss_lora-step00006677-state"))
        self.assertEqual(segments.following(self.runs, self.logs, "style1")[2], 3)  # train.py checks it (--short-epoch)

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

    def test_final_lora_without_finished_json(self):
        # sd-scripts saves the end state, then the LoRA. Cut off while writing the LoRA: the run goes on from its newest state.
        self.run_folder("style1", (3338,), stopped=3338)
        b = self.run_folder("style1_e02", (6000, 6677))
        lora(b / segments.FINAL, cut=3)
        self.assertEqual(self.next(), ("style1_e02b", b / "moss_lora-step00006677-state"))
        # Cut off after the whole LoRA, before finished.json: the training has ended, and finished.json is written now.
        lora(b / segments.FINAL)
        self.assertEqual(self.hand()[0], 3)
        self.assertEqual(json.loads((b / segments.DONE).read_text())["lora"], str(b / segments.FINAL))

    def test_a_run_that_planned_a_stop_never_ends_the_training(self):
        # Its folder cannot hold the final LoRA of the training, whatever lies there.
        self.run_folder("style1", (3338,), stopped=3338)
        b = self.run_folder("style1_e02", (6000, 6677))
        lora(b / segments.FINAL)
        (b / segments.PLANNED).write_text(json.dumps(dict(step=6677, rounds=4, of=20)))
        (b / "moss_lora-step00006677.safetensors").write_text("")
        with contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(self.next()[0], "style1_e03")  # The stop it saved, not the end
        self.assertFalse((b / segments.DONE).exists())

    def test_the_end_needs_the_final_lora(self):
        # finished.json without a whole final LoRA is not the end of the training: say so instead of either.
        self.run_folder("style1", (3338,), stopped=3338)
        b = self.run_folder("style1_e02", (6677,), done=True)
        with self.assertRaisesRegex(RuntimeError, "missing or not whole"):
            self.next()
        lora(b / segments.FINAL, cut=1)
        with self.assertRaisesRegex(RuntimeError, "missing or not whole"):
            self.next()

    def test_the_end_is_remembered(self):
        # Once the training has ended, the run folders may be moved: the chain still says it has finished.
        import shutil
        self.run_folder("style1", (3338,), stopped=3338)
        b = self.run_folder("style1_e02", final=True)
        self.assertEqual(self.hand()[0], 3)
        self.assertEqual(json.loads((self.runs / "style1.chain.json").read_text())["finished"], str(b / segments.FINAL))
        shutil.rmtree(b)
        self.assertEqual(self.hand()[0], 3)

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
        # The record of a chain whose folders and logs are gone: a new training of the name would not start from it
        (self.runs / "style2.chain.json").write_text(json.dumps(dict(stopped={"style2": 3338})))
        self.assertEqual([p.name for p in segments.taken(self.runs, self.logs, "style2")], ["style2.chain.json"])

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
        self.assertEqual(record, dict(stopped={"style1": 3338, "style1_e02": 6677}, handed=[]))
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
        plan = dict(stops=[[3338, 2], [6677, 4], [10016, 6]], of=20)
        a = self.run_folder("style1", (3338,), stopped=3338)
        (a / segments.PLANNED).write_text(json.dumps(dict(step=3338, rounds=2, of=20, stops=plan["stops"])))
        b = self.run_folder("style1_e02", (6000, 6677))
        (b / segments.PLANNED).write_text(json.dumps(dict(step=6677, rounds=4, of=20, stops=plan["stops"])))
        (b / "moss_lora-step00006677.safetensors").write_text("")
        with contextlib.redirect_stderr(io.StringIO()) as err:
            self.assertEqual(self.next(), ("style1_e03", b / "moss_lora-step00006677-state"))
        self.assertIn("ended before writing stopped.json", err.getvalue())
        stopped = json.loads((b / "stopped.json").read_text())
        self.assertEqual((stopped["step"], stopped["rounds"], Path(stopped["lora"]).name),
                         (6677, 4, "moss_lora-step00006677.safetensors"))
        self.assertEqual(json.loads((self.runs / "style1.chain.json").read_text())["plan"], plan)
        c = self.run_folder("style1_e03", (8000,))  # Its newest state is not the planned stop: cut off
        (c / segments.PLANNED).write_text(json.dumps(dict(step=10016, rounds=6, of=20, stops=plan["stops"])))
        self.assertEqual(self.next(), ("style1_e03b", c / "moss_lora-step00008000-state"))
        # The stop's state saved, its LoRA deleted by hand: still the stop. A retry from that state would train the
        # next short epoch under this one's label (train.py refuses it: --short-epoch).
        (c / "moss_lora-step00010016-state").mkdir()
        (c / "moss_lora-step00010016-state" / "train_state.json").write_text("{}")
        with contextlib.redirect_stderr(io.StringIO()) as err:
            self.assertEqual(self.next(), ("style1_e04", c / "moss_lora-step00010016-state"))
        self.assertIn("is missing; the state holds the same weights", err.getvalue())
        self.assertIsNone(json.loads((c / "stopped.json").read_text())["lora"])
        # Its stop_at.json lost as well: the chain's record of the plan says where short epoch 4 stops.
        d = self.run_folder("style1_e04", (13354,))
        with contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(self.next(), ("style1_e04b", d / "moss_lora-step00013354-state"))  # Not a stop in the plan
        record = json.loads((self.runs / "style1.chain.json").read_text())
        record["plan"]["stops"].append([13354, 8])
        (self.runs / "style1.chain.json").write_text(json.dumps(record))
        with contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(self.next(), ("style1_e05", d / "moss_lora-step00013354-state"))

    def test_two_runs_of_one_short_epoch(self):
        # A retry next to a run that stopped: one of them trained the next short epoch under the wrong label.
        self.run_folder("style1", (3338,), stopped=3338)
        self.run_folder("style1_e02", (6677,), stopped=6677)
        self.run_folder("style1_e02b", (8000,))
        with self.assertRaisesRegex(RuntimeError, "Two runs of the chain ran at once"):
            self.next()

    def test_a_label_handed_out_is_kept(self):
        # A run that died before its folder left only a log. The logs go with the instance: the record on the volume keeps
        # the label, so the retry after it is no gap.
        import shutil
        a = self.run_folder("style1", (3338,), stopped=3338)
        code, words, _ = self.hand()
        self.assertEqual((code, words[:3]), (0, ["style1_e02", "--short-epoch", "2"]))
        (self.logs / "style1_e02.log").write_text("Traceback: out of memory\n")
        code, words, _ = self.hand()
        self.assertEqual((code, words[0]), (0, "style1_e02b"))
        b = self.run_folder("style1_e02b", (4000,))
        shutil.rmtree(self.logs)
        self.logs.mkdir()
        code, words, _ = self.hand()
        self.assertEqual((code, words), (0, ["style1_e02c", "--short-epoch", "2", "--resume", str(b / "moss_lora-step00004000-state")]))
        self.assertEqual(json.loads((self.runs / "style1.chain.json").read_text())["handed"],
                         ["style1_e02", "style1_e02b", "style1_e02c"])
        self.assertEqual(a.name, "style1")

    def test_the_code_must_be_the_one_train_sh_was_written_for(self):
        # Research goes on while a short epoch trains. What the next one trains with may not change unseen.
        root = self.logs.parent
        (root / "train.py").write_text("print('the trainer')\n")
        digest = segments.code_digest(root)
        (root / "notes.md").write_text("not code")
        (root / "rs_moss" / "__pycache__").mkdir(parents=True)
        (root / "rs_moss" / "__pycache__" / "x.pyc").write_bytes(b"cache")
        self.assertEqual(segments.code_digest(root), digest)
        self.assertEqual(self.hand("0", digest)[0], 0)
        (root / "rs_moss" / "new.py").write_text("x = 1\n")
        code, words, err = self.hand("0", digest)
        self.assertEqual((code, words), (1, []))
        self.assertIn("is not the code train.sh was written for", err)
        self.assertEqual(json.loads((self.runs / "style1.chain.json").read_text())["handed"], ["style1"])  # Nothing new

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
        self.run_folder("style1", (3338,), stopped=3338)
        code, words, _ = self.hand()
        self.assertEqual(code, 0)
        label, flag, epoch, resume, state = words
        self.assertEqual((label, flag, epoch, resume, Path(state).name),
                         ("style1_e02", "--short-epoch", "2", "--resume", "moss_lora-step00003338-state"))


if __name__ == "__main__":
    unittest.main()
