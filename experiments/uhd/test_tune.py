"""CPU tests for tune.py: the real run.sh and argument parsers with a stand-in GPU and trainer."""
import contextlib
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from PIL import Image

import tune

HERE = Path(__file__).resolve().parent
RUN_DISK = tune.run_disk  # setUp takes it out: the test disk is small
SMI = """#!/bin/bash
case "$*" in *uuid*) echo GPU-test;; *) echo 97000;; esac
"""
AWK = """#!/bin/bash
echo 200000
"""
TRAINER = """#!{python}
import json, os, struct, sys, time
from pathlib import Path
sys.path.insert(0, {here!r})
if sys.argv[1:3] == ["-Bm", "rs_moss.segments"]:  # train.sh of short epochs asks which run comes next
    from rs_moss import segments
    sys.exit(segments.main(sys.argv[2:]))
import train
from rs_moss.schedule import expand, parse
import tomllib
argv = sys.argv[3:]
assert sys.argv[1:3] == ["-Bu", "train.py"]
assert not any(k.startswith("MOSS_LAZY_") for k in os.environ)
a = train.options(argv)
train.dataset_check(a.dataset)
spec = tomllib.loads(a.dataset.read_text())
expand(spec, parse(a.schedule))
fake = json.loads(Path(os.environ["FAKE"]).read_text())
kind = a.gb206 or ("bigvram" if a.big_vram else a.mode)
size = a.schedule.split(":")[0]
with open(os.environ["FAKE"] + ".log", "a") as f:
    print(json.dumps(dict(argv=argv, kind=kind, limit=os.getenv("MOSS_LIMIT"), ram=os.getenv("MOSS_RAM"), cached=os.environ["MOSS_CACHED"])), file=f)
if [kind, size] in fake["fail"] or a.resume and fake.get("resume_fails") or not a.audit and fake.get("save_fails"):
    sys.exit("CUDA out of memory")
a.output.mkdir()
images = [p for d in spec["datasets"] for s in d["subsets"] for p in Path(s["image_dir"]).glob("*.png")]
if os.environ["MOSS_CACHED"] == "0":
    assert (os.environ.get("MOSS_PREFETCH") == "0") == bool(a.audit)  # The real run prefetches.
    if "opening" in fake:
        print("Prefetch: 0 images, 0 workers, waited 0 s for them. Opened 4 here in", 4 * fake["opening"], "s")
    now = time.time()
    for k, p in enumerate(images):
        npz = p.with_name(p.stem + "_1x1_mosstilev1t1280o192.npz")
        npz.touch()
        os.utime(npz, (now + 2 * k, now + 2 * k))
if a.audit:
    assert a.audit == 1 or a.audit_warmup >= len(images) and a.epochs * len(images) >= a.audit
    state = fake["state"].get(kind, "same")
    side = fake.get("side", int(size)) // 8
    step = dict(shape=[side, side], output=state, weights=state, gradients=state, adam=state, reserved_MiB=80000,
                transfer=dict(local=None if kind == "boost" else 5))
    (a.output / "audit.json").write_text(json.dumps(dict(mean=fake["seconds"][kind][size], steps=[step] * a.audit)))
else:
    steps = a.epochs * len(images)
    # What the saved state keeps, and train.py refuses to resume under another value (midrun.tracked, the rate check)
    from PIL import Image
    from rs_moss.focus import Focus
    from rs_moss.schedule import Plan
    plan = Plan(a.schedule, a.epochs, a.seed, a.schedule_by, a.schedule_group, a.schedule_rounds)
    kept = dict(schedule=plan.text, seed=a.seed, focus=a.focus and Focus(a.focus, a.focus_weight, a.focus_lines, a.focus_below).text,
                captions=a.code_first, levels=a.even_noise, lr=a.lr)
    done = 0
    if a.resume and (a.resume / "data_position.json").is_file():
        saved = json.loads((a.resume / "data_position.json").read_text())
        for key, value in kept.items():
            if saved[key] != value:
                sys.exit(f"The saved run used --{{key}} {{saved[key]}}, not {{value}}. Resume with the same one")
        done = saved["done"]
    if a.stop_every_rounds:  # Stop where the planner stops, from the pictures as the trainer reads them
        shapes = {{}}
        for d in tomllib.loads(a.dataset.read_text())["datasets"]:
            for s in d["subsets"]:
                for p in Path(s["image_dir"]).glob("*.png"):
                    with Image.open(p) as image:
                        shapes[str(p)] = (s.get("num_repeats", 1), image.size)
        plan.arrange(shapes)
        every, left = plan.stops(a.stop_every_rounds), [s for s, _ in plan.stops(a.stop_every_rounds, done)]
        if a.short_epoch and a.short_epoch != len(every) - len(left) + 1:  # As train.py, before anything is trained
            sys.exit(f"--short-epoch {{a.short_epoch}}: this run would train short epoch {{len(every) - len(left) + 1}}")
        if left:
            (a.output / "stop_at.json").write_text(json.dumps(dict(step=left[0], rounds=0, of=0, stops=every)))
            state = a.output / "moss_lora-step{{:08d}}-state".format(left[0])
            state.mkdir()
            (state / "train_state.json").write_text("{{}}")
            (state / "data_position.json").write_text(json.dumps(dict(kept, done=left[0])))
            (a.output / "stopped.json").write_text(json.dumps(dict(step=left[0], state=str(state))))
            print("--stop-every-rounds: stopped at step", left[0])
            sys.exit(0)
    if a.save_every_steps:
        for s in range(a.save_every_steps, steps + 1, a.save_every_steps)[-2:]:
            (a.output / f"moss_lora-step{{s:08d}}-state").mkdir()
    header = json.dumps(dict(__metadata__=dict(time=str(time.time())), w=dict(dtype="U8", shape=[2], data_offsets=[0, 2]))).encode()
    data = b"no" if a.resume and fake.get("resume_differs") else b"ok"  # Else every run gives the same LoRA
    (a.output / "moss_lora.safetensors").write_bytes(struct.pack("<Q", len(header)) + header + data)
    if a.stop_every_rounds:
        (a.output / "finished.json").write_text(json.dumps(dict(lora=str(a.output / "moss_lora.safetensors"))))
"""
SECONDS = {"stock": {"512": 9, "768": 20}, "boost": {"512": 6, "768": 15}, "bigvram": {"512": 5, "768": 10},
           "linear8-pack": {"512": 4.5, "768": 9.5}, "linear8-dense": {"512": 4, "768": 8}}
CARD = {"name": "NVIDIA RTX PRO 6000 Blackwell Workstation Edition", "uuid": "GPU-test", "memory.total": "97887",
        "memory.free": "97000", "power.limit": "600.00", "power.max_limit": "600.00", "mig.mode.current": "Disabled",
        "driver_version": "1", "sms": 188, "sm": [12, 0], "vram": 97887}


class TuneTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch.object(tune, "ROOT", self.root))
        shutil.copy(HERE / "run.sh", self.root)
        for name in (".runtime/revision", "rs_moss/build/kv.so", "rs_moss/build/ada_dstream.so", "models/tokenizer",
                     *("models/" + m for m in tune.MODELS)):
            path = self.root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.touch()
        tools = self.root / "bin"
        tools.mkdir()
        python = tools / "python"
        for path, text in ((tools / "nvidia-smi", SMI), (tools / "awk", AWK),
                           (python, TRAINER.format(python=sys.executable, here=str(HERE)))):
            path.write_text(text)
            path.chmod(0o755)
        self.runs = self.root / "runs"
        self.images = self.root / "그림 folder"
        self.images.mkdir()
        self.runs.mkdir()
        for i, size in enumerate([(800, 800), (1200, 700), (700, 1200), (900, 800), (1600, 500), (300, 300)]):
            Image.new("RGB", size).save(self.images / f"{i}.png")
            (self.images / f"{i}.txt").write_text("a")
        self.config()
        self.fake = self.root / "fake.json"
        self.enterContext(patch.dict(os.environ, {
            "PATH": f"{tools}:{os.environ['PATH']}", "FAKE": str(self.fake), "MOSS_RUNS": str(self.runs), "MOSS_LIMIT": "13600"}))
        os.environ.pop("MOSS_MODELS", None)
        self.enterContext(patch.object(sys, "executable", str(python)))
        self.enterContext(patch("rs_moss.staging.available", lambda: 200 << 30))
        self.card = dict(CARD)
        self.enterContext(patch.object(tune, "device", lambda gpu: self.card))
        self.enterContext(patch.object(tune, "run_disk", lambda a, every: 0))  # The disk a real short epoch writes

    def config(self, extra=""):
        (self.runs / "custom.toml").write_text(f"""
[general]
caption_extension = ".txt"
enable_bucket = true
bucket_no_upscale = true
[[datasets]]
batch_size = 1
[[datasets.subsets]]
image_dir = {json.dumps(str(self.images), ensure_ascii=False)}
num_repeats = 2
{extra}
""")

    def tune(self, *argv, **fake):
        self.fake.write_text(json.dumps(dict(dict(seconds=SECONDS, state={"linear8-pack": "a", "linear8-dense": "b"}, fail=[]), **fake)))
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            code = tune.main(["--schedule", "512:75%,768:25%", "--rank", "64", *argv])
        self.out = out.getvalue()
        self.work = next(iter(sorted(self.runs.glob("tune*"), reverse=True)), None)
        log = Path(str(self.fake) + ".log")
        self.calls = [json.loads(x) for x in log.read_text().splitlines()] if log.exists() else []
        self.report = json.loads((self.work / "report.json").read_text()) if self.work and (self.work / "report.json").exists() else None
        return code

    def test_fastest_exact_option_wins(self):
        self.assertEqual(self.tune(), 0, getattr(self, "out", ""))
        picked = self.report["picked"]
        self.assertEqual((picked["pick"], picked["lossy"]), ("bigvram", "linear8-dense".replace("linear8-", "fp8")))
        # 6 images x 2 repeats: 9 steps at 512 and 3 at 768.
        self.assertAlmostEqual(picked["hours"]["bigvram"], (9 * 5 + 3 * 10) / 3600)
        self.assertAlmostEqual(picked["lossy_gain"], 1 - (9 * 4 + 3 * 8) / 75)
        self.assertIn("--allow-lossy", self.out)
        self.assertEqual(self.report["results"]["boost"]["768"]["recompute"], True)
        self.assertEqual(self.report["cache_seconds"], {"512": 2, "768": 2})
        self.assertTrue(self.report["smoke"]["resume_same"])
        self.assertEqual(len(list(self.work.glob("*_save/*-state"))), 0)
        self.assertEqual([c["cached"] for c in self.calls].count("0"), 2)
        for c in self.calls:
            self.assertEqual(c["limit"], None if "--big-vram" in c["argv"] else str(97887 - 2048))
        script = (self.work / "train.sh").read_text()
        for text in ("--big-vram", "--schedule 512:75%,768:25%", "--rank 64", "--noise-levels pretrain", "--save-state"):
            self.assertIn(text, script)
        self.assertNotIn("gb206", script)
        with patch.dict(os.environ, MOSS_LAZY_KEEP="0.5"):  # The stand-in trainer stops if this arrives.
            subprocess.run(["bash", self.work / "train.sh"], check=True, capture_output=True)
        self.assertTrue((self.runs / "style1/moss_lora.safetensors").is_file())
        fixed = (self.runs / "fixed.json").read_text()
        self.assertEqual(self.tune("--check", "--allow-lossy"), 0)  # The name is taken now: a check only, nothing is fixed
        self.assertIn("이미 시작한 학습의 이름입니다", self.out)
        self.assertEqual((self.runs / "fixed.json").read_text(), fixed)
        with self.assertRaises(SystemExit), patch("sys.stderr", new_callable=io.StringIO) as err:
            self.tune("--allow-lossy")
        self.assertIn("add --continue", err.getvalue())
        self.assertEqual((self.runs / "fixed.json").read_text(), fixed)

    def test_short_epochs(self):
        flags = "--schedule-rounds", "2", "--epochs", "2", "--stop-every-rounds", "1"
        self.assertEqual(self.tune(*flags), 0, self.out)
        self.assertTrue(self.report["smoke"]["stop_same"])
        self.assertIn("짧은 에포크 시험: 멈춘 뒤 이어서 학습한 LoRA가 한 번에 학습한 것과 같음", self.out)
        self.assertIn("짧은 에포크 4번 (`--stop-every-rounds 1`)", self.out)
        self.assertEqual(len(self.report["stops"]), 3)
        self.assertEqual(list(self.work.glob("*_stop/*-state")), [])  # Test states are removed
        train_sh = self.runs / "style1.train.sh"  # Called for every short epoch, so not in the test folder
        self.assertFalse((self.work / "train.sh").exists())
        self.assertIn(f"- 실행: `bash {train_sh}`", self.out)
        self.assertIn("- 디스크: 캐시 약", self.out)
        script = train_sh.read_text()
        self.assertIn("--stop-every-rounds 1", script)
        self.assertEqual(json.loads((self.runs / "style1.run.json").read_text())["options"]["exact"]["name"], "bigvram")
        before = len(self.calls)
        for k in range(4):  # Every call trains one short epoch and ends
            done = subprocess.run(["bash", train_sh], capture_output=True, text=True)
            self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
            for work in self.runs.glob("tune*"):  # The test folders may go once the test is reported
                shutil.rmtree(work)
        runs = sorted(p.name for p in self.runs.iterdir() if p.name.startswith("style1") and p.is_dir())
        self.assertEqual(runs, ["style1", "style1_e02", "style1_e03", "style1_e04"])
        calls = [json.loads(x) for x in Path(str(self.fake) + ".log").read_text().splitlines()][before:]
        resumed = [c["argv"][c["argv"].index("--resume") + 1] if "--resume" in c["argv"] else None for c in calls]
        images, _ = tune.scan(self.runs / "custom.toml")
        stops = [s for s, _ in tune.short_epochs(tune.options(["--schedule", "512:75%,768:25%", "--rank", "64", *flags]), images)]
        self.assertEqual([r and Path(r).relative_to(self.runs).as_posix() for r in resumed],
                         [None, *(f"{runs[k]}/moss_lora-step{stops[k]:08d}-state" for k in range(3))])
        self.assertTrue((self.runs / "style1_e04/moss_lora.safetensors").is_file())
        done = subprocess.run(["bash", train_sh], capture_output=True, text=True)
        self.assertEqual(done.returncode, 3)  # Finished: nothing more starts
        self.assertIn("finished", done.stderr)
        with self.assertRaises(SystemExit), patch("sys.stderr"):
            tune.options(["--schedule", "512", "--schedule-rounds", "2", "--epochs", "2", "--stop-every-rounds", "4"])

    def test_leave_vram(self):
        # The user keeps 16 GiB of the card for research: the trainer is capped, --big-vram is measured but not chosen.
        self.assertEqual(self.tune("--leave-vram", "16"), 0, self.out)
        picked = self.report["picked"]
        self.assertEqual((picked["pick"], sorted(picked["compare"])), ("boost", ["bigvram", "stock"]))
        self.assertIn("bigvram", picked["hours"])
        limit, ram = str(97887 - 16 * 1024), str(32768 + 60 * 32 + 16 * 1024)  # rank 64
        for c in self.calls:
            if c["kind"] == "stock":
                self.assertEqual((c["limit"], c["ram"]), (str(97887 - 2048), None))
            elif "--big-vram" in c["argv"]:
                self.assertEqual((c["limit"], c["ram"]), (None, None))
            else:  # boost, the caches, the save test and the 8-bit options run as training will
                self.assertEqual((c["limit"], c["ram"]), (limit, ram), c)
        self.assertTrue(any("--gb206" in c["argv"] and "--big-vram" not in c["argv"] for c in self.calls))
        script = (self.work / "train.sh").read_text()
        self.assertNotIn("--big-vram", script)
        self.assertIn(f"export MOSS_LIMIT={limit}\nexport MOSS_RAM={ram}\n", script)
        self.assertIn("연구용으로 VRAM 16 GiB를 남깁니다", self.out)
        self.assertIn("`--big-vram`(연구용 자리 없음)과 비교: 1에포크", self.out)
        self.assertIn("비교용 (쓰지 않음)", self.out)
        self.assertIn("기준 (학습에는 쓰지 않음)", self.out)
        self.assertIn("python -m rs_moss.alongside --vram 14 --ram 12", self.out)
        before = len(self.calls)
        subprocess.run(["bash", self.work / "train.sh"], check=True, capture_output=True)
        run = json.loads(Path(str(self.fake) + ".log").read_text().splitlines()[before])
        self.assertEqual((run["limit"], run["ram"]), (limit, ram))
        self.card["vram"] = 50000  # Less than 40 GiB would be left for training
        self.assertEqual(self.tune("--check", "--name", "other"), 2)
        self.assertIn("학습에 남는 VRAM이 40 GiB보다 적습니다", self.out)
        with self.assertRaises(SystemExit), patch("sys.stderr"):
            tune.options(["--schedule", "512", "--leave-vram", "-1"], self.root / "elsewhere")

    def test_continue_after_a_stop(self):
        # After a stop the user allows a new speed option: the same train.sh is written again from the test's choice, and
        # the next run continues. No test runs again, and the test folders may be gone.
        flags = "--schedule-rounds", "2", "--epochs", "2", "--stop-every-rounds", "1", "--leave-vram", "16"
        self.assertEqual(self.tune(*flags), 0, self.out)
        train_sh, record = self.runs / "style1.train.sh", self.runs / "style1.run.json"
        first = train_sh.read_text()
        self.assertNotIn("--big-vram", first)
        subprocess.run(["bash", train_sh], check=True, capture_output=True)
        for work in self.runs.glob("tune*"):
            shutil.rmtree(work)
        with self.assertRaises(SystemExit), patch("sys.stderr"):
            tune.options(["--schedule", "512:75%,768:25%", "--continue", "--check"], self.runs)
        before = len(Path(str(self.fake) + ".log").read_text().splitlines())
        self.assertEqual(self.tune(*flags, "--continue"), 0, self.out)
        self.assertEqual(len(self.calls), before)  # No test ran again
        self.assertIn("다음 실행: `style1_e02`", self.out)
        images, _ = tune.scan(self.runs / "custom.toml")
        stops = [s for s, _ in tune.short_epochs(tune.options(["--schedule", "512:75%,768:25%", "--rank", "64", *flags]), images)]
        self.assertEqual(len(stops), 3)
        self.assertIn(f"- 남은 멈춤: 2번 ({stops[1]:,}, {stops[2]:,}스텝)", self.out)
        self.assertIn(f"- 실행: `bash {train_sh}` (짧은 에포크마다 같은 파일)", self.out)
        self.assertEqual(train_sh.read_text(), first)
        self.assertEqual([h["at"] for h in json.loads(record.read_text())["history"]], ["style1_e02"])
        subprocess.run(["bash", train_sh], check=True, capture_output=True)
        self.assertTrue((self.runs / "style1_e02/stopped.json").is_file())
        # The user allows 8-bit products: the test's 8-bit option, with the same cap
        self.assertEqual(self.tune(*flags, "--allow-lossy", "--continue"), 0, self.out)
        script = train_sh.read_text()
        self.assertIn("--gb206 linear8-dense", script)
        self.assertIn(f"export MOSS_LIMIT={97887 - 16 * 1024}\n", script)
        self.assertIn("8비트 설정(", self.out)
        self.assertTrue(json.loads((self.runs / "fixed.json").read_text())["allow_lossy"])
        # ... and takes it back after the next measure: only the user's word may change it again
        self.assertEqual(self.tune(*flags, "--continue"), 0)
        self.assertIn("--gb206 linear8-dense", train_sh.read_text())  # Fixed
        self.assertEqual(self.tune(*flags, "--no-allow-lossy", "--change-fixed", "--continue"), 0, self.out)
        self.assertEqual(train_sh.read_text(), first)
        # More room for research: results stay, the speed was not measured with this cap
        self.assertEqual(self.tune(*flags[:-1], "24", "--change-fixed", "--continue"), 0, self.out)
        self.assertIn(f"export MOSS_LIMIT={97887 - 24 * 1024}\n", train_sh.read_text())
        self.assertIn("시험한 16 GiB 대신 24 GiB", self.out)
        for k in range(2):
            subprocess.run(["bash", train_sh], check=True, capture_output=True)
        self.assertTrue((self.runs / "style1_e04/moss_lora.safetensors").is_file())
        self.assertEqual(self.tune(*flags[:-1], "24", "--continue"), 2)
        self.assertIn("학습이 이미 끝났습니다", self.out)
        with self.assertRaises(SystemExit), patch("sys.stderr", new_callable=io.StringIO) as err:
            self.tune(*flags[:-1], "24", "--continue", "--name", "nobody")
        self.assertIn("no run of --name nobody has started", err.getvalue())

    def test_continue_refuses_what_the_run_began_with(self):
        # The saved state refuses another noise spread, masks, captions, schedule, seed or rate, and the rest would not be
        # the tested run: --continue says so before it writes anything, instead of a train.sh that cannot resume.
        flags = "--schedule-rounds", "2", "--epochs", "2", "--stop-every-rounds", "1", "--leave-vram", "16"
        self.assertEqual(self.tune(*flags), 0, self.out)
        train_sh = self.runs / "style1.train.sh"
        subprocess.run(["bash", train_sh], check=True, capture_output=True)
        first, fixed, record = train_sh.read_text(), (self.runs / "fixed.json").read_text(), (self.runs / "style1.run.json").read_text()
        for change, text in ((["--even-noise"], "--even-noise 끔 → 켬"), (["--seed", "7"], "--seed 42 → 7"),
                             (["--lr", "0.0002", "--change-fixed"], "--lr 0.0001 → 0.0002"),
                             (["--schedule-rounds", "3", "--change-fixed"], "--schedule-rounds 2 → 3"),
                             (["--alpha", "32"], "--alpha 없음 → 32.0")):
            with self.subTest(change):
                self.assertEqual(self.tune(*flags, *change, "--continue"), 2, self.out)
                self.assertIn(text, self.out)
                self.assertIn("아무것도 바꾸지 않았습니다", self.out)
                self.assertEqual((train_sh.read_text(), (self.runs / "fixed.json").read_text(),
                                  (self.runs / "style1.run.json").read_text()), (first, fixed, record))
        # The same mixture written differently is the same schedule
        self.assertEqual(self.tune(*flags[:-2], "--continue", "--leave-vram", "16", "--schedule", "512:3,768:1"), 0, self.out)
        # Had it been let through, the trainer would refuse the state: the stand-in does as train.py
        bad = first.replace("--noise-levels pretrain", "--noise-levels pretrain --even-noise")
        (self.root / "bad.sh").write_text(bad)
        done = subprocess.run(["bash", self.root / "bad.sh"], capture_output=True, text=True)
        self.assertIn("Resume with the same one", Path(self.root / "logs/style1_e02.log").read_text() + done.stdout + done.stderr)

    def test_continue_cannot_turn_the_research_room_on(self):
        # Turning it on or off is the test's decision: it changes which speed options may be chosen.
        flags = "--schedule-rounds", "2", "--epochs", "2", "--stop-every-rounds", "1"
        self.assertEqual(self.tune(*flags), 0)
        subprocess.run(["bash", self.runs / "style1.train.sh"], check=True, capture_output=True)
        fixed = (self.runs / "fixed.json").read_text()
        self.assertEqual(self.tune(*flags, "--leave-vram", "16", "--continue"), 2)
        self.assertIn("--leave-vram을 켜고 끄는 것은 시험에서 정합니다", self.out)
        self.assertEqual((self.runs / "fixed.json").read_text(), fixed)

    def test_continue_waits_for_the_running_short_epoch(self):
        flags = "--schedule-rounds", "2", "--epochs", "2", "--stop-every-rounds", "1"
        self.assertEqual(self.tune(*flags), 0, self.out)
        subprocess.run(["bash", self.runs / "style1.train.sh"], check=True, capture_output=True)
        import fcntl
        with open(self.root / "logs/run.lock", "a") as lock:  # As run.sh holds it while it trains
            fcntl.flock(lock, fcntl.LOCK_EX)
            self.assertEqual(self.tune(*flags, "--continue"), 2)
            self.assertIn("지금 돌고 있습니다", self.out)
            self.assertEqual(self.tune(*flags, "--check"), 2)  # RAM and VRAM hold the trainer: nothing to measure
            self.assertIn("점검하세요", self.out)
            done = subprocess.run(["bash", self.runs / "style1.train.sh"], capture_output=True, text=True)
            self.assertEqual((done.returncode, done.stderr.strip()), (2, "학습이 이미 돌고 있습니다"))
        self.assertEqual(self.tune(*flags, "--continue"), 0, self.out)
        # run.sh replaced while a short epoch trains (git pull, an editor): the lock is another file, so it still holds.
        with open(self.root / "logs/run.lock", "a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            moved = self.root / "run.sh.new"
            shutil.copy(self.root / "run.sh", moved)
            os.replace(moved, self.root / "run.sh")
            done = subprocess.run(["bash", self.runs / "style1.train.sh"], capture_output=True, text=True)
            self.assertEqual(done.returncode, 2, done.stdout + done.stderr)

    def test_continue_when_nothing_was_saved(self):
        # The first short epoch died before its first save (say while caching): an approved change still applies,
        # and the next run starts the first short epoch again.
        flags = "--schedule-rounds", "2", "--epochs", "2", "--stop-every-rounds", "1"
        self.assertEqual(self.tune(*flags, "--leave-vram", "16"), 0, self.out)
        (self.root / "logs").mkdir(exist_ok=True)
        (self.root / "logs/style1.log").write_text("CUDA out of memory\n")
        self.assertEqual(self.tune(*flags, "--leave-vram", "20", "--change-fixed", "--continue"), 0, self.out)
        self.assertIn("다음 실행: `style1_e01b`, 첫 짧은 에포크를 처음부터", self.out)
        self.assertIn(f"export MOSS_LIMIT={97887 - 20 * 1024}\n", (self.runs / "style1.train.sh").read_text())

    def test_continue_counts_only_the_disk_still_needed(self):
        flags = "--schedule-rounds", "2", "--epochs", "2", "--stop-every-rounds", "1"
        self.assertEqual(self.tune(*flags), 0, self.out)
        subprocess.run(["bash", self.runs / "style1.train.sh"], check=True, capture_output=True)
        a = tune.options(["--schedule", "512:75%,768:25%", "--rank", "64", *flags])
        images, _ = tune.scan(self.runs / "custom.toml")
        stops = tune.short_epochs(a, images)
        _, _, saves = tune.needs(a, images)
        _, _, left = tune.needs(a, images, stops[1][0])
        # Two stops fewer, and the hourly saves of the steps done, at rank 64
        self.assertAlmostEqual(saves - left, ((stops[1][0] / 400 + 2) * 2.4e9 + 2 * 14e9) / 8, delta=1)
        seen, real = [], tune.needs

        def needs(a, images, done=0):  # Caches too big for any disk
            seen.append(done)
            rows, _, saves = real(a, images, done)
            return rows, 1e15, saves

        with patch.object(tune, "needs", needs):  # They are written before the first step, so all there by now
            self.assertEqual(self.tune(*flags, "--continue"), 0, self.out)
            self.assertEqual(seen, [stops[0][0]])
            self.assertEqual(self.tune(*flags, "--check", "--name", "other"), 2)
        self.assertIn("디스크가 부족합니다", self.out)

    def test_a_failed_short_epoch_test_starts_nothing(self):
        # Every short epoch after the first resumes: if that fails or gives another LoRA, no train.sh, and --go starts nothing.
        flags = "--schedule-rounds", "2", "--epochs", "2", "--stop-every-rounds", "1"
        for fake in (dict(resume_fails=True), dict(resume_differs=True)):
            name = f"s{len(fake)}{sorted(fake)[0][7]}"
            self.assertEqual(self.tune(*flags, "--go", "--max-hours", "100", "--name", name, **fake), 1, self.out)
            self.assertIn("train.sh를 만들지 않았습니다", self.out)
            self.assertFalse((self.runs / f"{name}.train.sh").exists())
            self.assertFalse((self.runs / f"{name}.run.json").exists())
            self.assertFalse((self.runs / name).exists())
            self.assertNotIn("학습 시작", self.out)
        # A test passed, then a test of new values failed before any run began: the old train.sh must not be left to run
        # with values that are no longer the fixed ones, and --continue has no run to go on from.
        self.assertEqual(self.tune(*flags, "--name", "again"), 0, self.out)
        self.assertTrue((self.runs / "again.train.sh").is_file())
        self.assertEqual(self.tune(*flags, "--name", "again", "--lr", "0.0002", "--change-fixed", resume_differs=True), 1)
        self.assertIn("테스트한 값이 지금 고정한 값과 다릅니다(--lr)", self.out)
        self.assertFalse((self.runs / "again.train.sh").exists())
        self.assertFalse((self.runs / "again.run.json").exists())
        with self.assertRaises(SystemExit), patch("sys.stderr", new_callable=io.StringIO) as err:
            self.tune(*flags, "--name", "again", "--continue")
        self.assertIn("no run of --name again has started", err.getvalue())

    def test_new_values_leave_no_old_train_sh(self):
        # fixed.json changes at once, also for --check and for a test that stops in its checks. A train.sh of a run that
        # never began, written for the old values, must not be left to start with them.
        flags = "--schedule-rounds", "2", "--epochs", "2", "--stop-every-rounds", "1"
        self.assertEqual(self.tune(*flags), 0, self.out)
        self.assertEqual(self.tune(*flags, "--check"), 0, self.out)  # The same values: it stays
        self.assertTrue((self.runs / "style1.train.sh").is_file())
        self.assertEqual(self.tune(*flags, "--check", "--lr", "0.0002", "--change-fixed"), 0, self.out)
        self.assertIn("테스트한 값이 지금 고정한 값과 다릅니다(--lr)", self.out)
        self.assertFalse((self.runs / "style1.train.sh").exists())
        self.assertFalse((self.runs / "style1.run.json").exists())
        self.assertEqual(self.tune(*flags, "--name", "other"), 0, self.out)
        self.card["sm"] = [9, 0]  # The checks stop this one
        self.assertEqual(self.tune(*flags, "--name", "other", "--seed", "7", "--change-fixed"), 2, self.out)
        self.assertIn("지원하지 않는 GPU", self.out)
        self.assertFalse((self.runs / "other.train.sh").exists())
        self.card["sm"] = [12, 0]
        # A run that began keeps its train.sh: --continue holds it to the values it began with.
        self.assertEqual(self.tune(*flags, "--name", "third"), 0, self.out)
        subprocess.run(["bash", self.runs / "third.train.sh"], check=True, capture_output=True)
        self.assertEqual(self.tune(*flags, "--name", "fourth", "--seed", "8", "--change-fixed", "--check"), 0, self.out)
        self.assertTrue((self.runs / "third.train.sh").is_file())

    def test_check_of_a_started_run_weighs_what_is_left(self):
        # The caches and the saves already on the disk are not asked for again.
        flags = "--schedule-rounds", "2", "--epochs", "2", "--stop-every-rounds", "1"
        self.assertEqual(self.tune(*flags), 0, self.out)
        subprocess.run(["bash", self.runs / "style1.train.sh"], check=True, capture_output=True)
        real = tune.needs
        with patch.object(tune, "needs", lambda a, images, done=0: (*real(a, images, done)[:1], 1e15, real(a, images, done)[2])):
            self.assertEqual(self.tune(*flags, "--check"), 0, self.out)
        self.assertIn("이미 시작한 학습의 이름입니다", self.out)

    def test_listings_and_masks_are_known_by_their_contents(self):
        # As train.py knows them: the same file written as another path goes on; the same path with other contents does not.
        groups = self.root / "groups.json"
        groups.write_text(json.dumps({str(self.images / f"{i}.png"): "a" if i < 3 else "b" for i in range(6)}))
        masks = self.root / "focus"
        masks.mkdir()
        for i in range(0, 6, 2):
            with Image.open(self.images / f"{i}.png") as image:
                Image.new("L", image.size, 128).save(masks / f"{i}.png")
        (masks / "focus.json").write_text(json.dumps({str(self.images / f"{i}.png"): f"{i}.png" for i in range(0, 6, 2)}))
        flags = ("--schedule-rounds", "2", "--epochs", "2", "--stop-every-rounds", "1", "--schedule-by", "size",
                 "--schedule-group", str(groups), "--focus", str(masks))
        self.assertEqual(self.tune(*flags), 0, self.out)
        train_sh = self.runs / "style1.train.sh"
        subprocess.run(["bash", train_sh], check=True, capture_output=True)
        other = [*flags[:8], "--schedule-group", str(self.root) + "//groups.json", "--focus", str(masks) + "/."]
        self.assertEqual(self.tune(*other, "--continue"), 0, self.out)
        done = subprocess.run(["bash", train_sh], capture_output=True, text=True)
        self.assertEqual(done.returncode, 0, done.stdout + done.stderr)  # The trainer resumes as well
        for path, edit in ((groups, lambda: groups.write_text(groups.read_text().replace('"b"', '"c"'))),
                           (masks / "0.png", lambda: Image.new("L", (800, 800), 255).save(masks / "0.png"))):
            with self.subTest(path.name):
                kept = path.read_bytes()
                edit()
                self.assertEqual(self.tune(*flags, "--continue"), 2, self.out)
                self.assertIn("(내용이 바뀜)", self.out)
                path.write_bytes(kept)
        self.assertEqual(self.tune(*flags, "--continue"), 0, self.out)

    def test_a_leftover_chain_record_is_refused(self):
        # An earlier training of the name lost its folders and logs, but its record of the chain is there: a new test of
        # the name would write a train.sh that cannot start.
        (self.runs / "style1.chain.json").write_text(json.dumps(dict(stopped={"style1": 3})))
        with self.assertRaises(SystemExit), patch("sys.stderr", new_callable=io.StringIO) as err:
            self.tune("--schedule-rounds", "2", "--epochs", "2", "--stop-every-rounds", "1")
        self.assertIn("style1.chain.json", err.getvalue())

    def test_continue_go_counts_the_caches_still_to_build(self):
        # The first short epoch died before its first save: the next one builds the caches before it trains.
        flags = "--schedule-rounds", "2", "--epochs", "2", "--stop-every-rounds", "1"
        self.assertEqual(self.tune(*flags), 0, self.out)
        record = json.loads((self.runs / "style1.run.json").read_text())
        (self.root / "logs").mkdir(exist_ok=True)
        (self.root / "logs/style1.log").write_text("CUDA out of memory\n")
        train, cache = record["options"]["exact"]["hours"] * 2 / 4, record["cache_hours"]
        self.assertGreater(cache, 0)
        self.assertEqual(self.tune(*flags, "--continue", "--go", "--max-hours", str(train + cache / 2)), 3, self.out)
        self.assertIn("짧은 에포크 하나와 남은 캐시에 예상", self.out)

    def test_changed_code_needs_the_cpu_checks(self):
        # Research goes on in its own worktree while a short epoch trains. If the training checkout changes anyway, the
        # next short epoch does not start on it until the CPU checks of resuming have passed and train.sh is written again.
        flags = "--schedule-rounds", "2", "--epochs", "2", "--stop-every-rounds", "1"
        self.assertEqual(self.tune(*flags), 0, self.out)
        train_sh = self.runs / "style1.train.sh"
        subprocess.run(["bash", train_sh], check=True, capture_output=True)
        (self.root / "rs_moss" / "idea.py").write_text("ON = False\n")
        done = subprocess.run(["bash", train_sh], capture_output=True, text=True)
        self.assertEqual(done.returncode, 1)
        self.assertIn("is not the code train.sh was written for", done.stderr)
        self.assertFalse((self.runs / "style1_e02").exists())
        first, calls = train_sh.read_text(), []
        with patch.object(tune, "code_checks", lambda: calls.append(1) or (False, "check_midrun.py: FAILED")):
            self.assertEqual(self.tune(*flags, "--continue"), 2, self.out)
        self.assertIn("CPU 재개 시험이 실패했습니다", self.out)
        self.assertEqual((train_sh.read_text(), calls), (first, [1]))
        with patch.object(tune, "code_checks", lambda: calls.append(2) or (True, "")):
            self.assertEqual(self.tune(*flags, "--continue"), 0, self.out)
            self.assertIn("CPU 재개 시험(", self.out)
            self.assertEqual(self.tune(*flags, "--continue"), 0, self.out)  # The same code again: no checks
        self.assertEqual(calls, [1, 2])
        done = subprocess.run(["bash", train_sh], capture_output=True, text=True)
        self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
        self.assertTrue((self.runs / "style1_e02/stopped.json").is_file())

    def test_names_and_room(self):
        for name in ("tuned", "tune2", "style1_e02", "style1_e02b", "x_e10"):
            with self.subTest(name), self.assertRaises(SystemExit), patch("sys.stderr"):
                tune.options(["--schedule", "512", "--name", name])
        for leave in ("1", "3", "-1"):
            with self.subTest(leave), self.assertRaises(SystemExit), patch("sys.stderr"):
                tune.options(["--schedule", "512", "--leave-vram", leave])
        self.assertEqual(tune.options(["--schedule", "512", "--leave-vram", "4"]).leave_vram, 4)
        self.assertEqual(tune.options(["--schedule", "512", "--name", "style1d"]).name, "style1d")

    def test_short_epochs_check_the_disk(self):
        flags = "--schedule-rounds", "2", "--epochs", "2", "--stop-every-rounds", "1"
        with patch.object(tune, "run_disk", lambda a, every: 1e15):  # More than any disk
            self.assertEqual(self.tune(*flags), 0, self.out)
        self.assertIn('"$PWD/logs" 1000000000000000 ', (self.runs / "style1.train.sh").read_text())
        done = subprocess.run(["bash", self.runs / "style1.train.sh"], capture_output=True, text=True)
        self.assertEqual(done.returncode, 1)
        self.assertIn("GB free", done.stderr)
        self.assertFalse((self.runs / "style1").exists())
        a = tune.options(["--schedule", "2560:3,3072:1", "--rank", "512", *flags])
        a.longest = 3338  # A short epoch of the user's run, saved every 500 steps: 3 states and 9 LoRA files
        self.assertAlmostEqual(RUN_DISK(a, 500) / 1e9, 3 * 14 + (3338 / 500 + 2) * 2.4, places=3)

    def test_leave_vram_zero_and_stock(self):
        # 0: nothing is left, but --big-vram stays out and the activations still go to RAM instead of being recomputed.
        self.assertEqual(self.tune("--leave-vram", "0"), 0, self.out)
        self.assertEqual(self.report["picked"]["pick"], "boost")
        ram = str(32768 + 60 * 32)
        for c in self.calls:
            if c["kind"] == "boost":
                self.assertEqual((c["limit"], c["ram"]), (str(97887 - 2048), ram))
        script = (self.work / "train.sh").read_text()
        self.assertIn(f"export MOSS_RAM={ram}\n", script)
        self.assertNotIn("MOSS_LIMIT", script)
        self.assertNotIn("--big-vram", script)
        # The stock trainer ran without the caps, so it is never what trains under --leave-vram.
        state = {"boost": "other", "linear8-pack": "a", "linear8-dense": "b"}
        self.assertEqual(self.tune("--leave-vram", "16", "--change-fixed", "--name", "other", state=state), 1)
        self.assertIn("쓸 수 있는 설정이 없습니다", self.out)
        self.assertFalse((self.work / "train.sh").exists())

    def test_leftover_runs_of_the_name_are_refused(self):
        (self.runs / "style1_e02").mkdir()
        before = (self.runs / "fixed.json").read_text() if (self.runs / "fixed.json").exists() else None
        with self.assertRaises(SystemExit), patch("sys.stderr", new_callable=io.StringIO) as err:
            self.tune("--lr", "0.0002")
        self.assertIn("already has runs", err.getvalue())
        self.assertEqual((self.runs / "fixed.json").read_text() if (self.runs / "fixed.json").exists() else None, before)
        self.assertEqual(self.tune("--check"), 0)
        self.assertIn("이미 시작한 학습의 이름입니다", self.out)
        self.assertEqual(self.tune("--check", "--name", "style1d"), 0)  # Another LoRA's name that starts the same
        self.assertNotIn("이미 시작한 학습의 이름입니다", self.out)

    def test_fixed_values_never_change(self):
        # Even when nothing fits, the user's values stay.
        everything = [[k, s] for k in SECONDS for s in ("512", "768")]
        self.assertEqual(self.tune("--lr", "0.0002", "--save-every-steps", "700", fail=[x for x in everything if x[0] != "bigvram"]
                                   + [["bigvram", "768"]]), 1)
        self.assertIn("고정한 값은 바꾸지 않았습니다", self.out)
        for c in self.calls:
            for key, value in (("--rank", "64"), ("--lr", "0.0002")):
                self.assertEqual(c["argv"][c["argv"].index(key) + 1], value)
        before = (self.runs / "fixed.json").read_text()
        for change in (["--rank", "32"], ["--schedule", "512:50%,768:50%"], ["--allow-lossy", "--lr", "1"]):
            with self.assertRaises(SystemExit), patch("sys.stderr"):
                tune.options(change, self.runs)
        self.assertEqual((self.runs / "fixed.json").read_text(), before)
        # Omitted values come back, and the same mixture may be written differently.
        a = tune.options(["--schedule", "512:3,768:1"], self.runs)
        self.assertEqual((a.rank, a.lr, a.save_every_steps, a.entries), (64, 0.0002, 700, [(512, 3), (768, 1)]))
        self.assertNotIn("epochs", a.fixed)
        a = tune.options(["--rank", "32", "--change-fixed"], self.runs)
        self.assertEqual((a.rank, a.lr), (32, 0.0002))
        self.assertEqual(tune.options([], self.runs).rank, 32)

    def test_cache_time_with_prefetching(self):
        # The VAE takes 2 - 1.6 s. Workers need 1.6 s each, and half as much again when they run together.
        for workers, seconds in ((8, 0.4), (2, 1.2), (1, 2), (0, 2)):
            with self.subTest(workers=workers), patch("rs_moss.prefetch.plan", return_value=(workers, 1)):
                self.assertEqual(self.tune("--name", f"w{workers}", opening=1.6), 0)
                self.assertAlmostEqual(self.report["cache_seconds"]["512"], seconds, places=1)

    def test_largest_of_each_skin(self):
        for path in self.images.iterdir():
            path.rename(path.with_name("skin" + "aabbab"[int(path.stem)] + "_" + path.name))
        flags = "--schedule-by", "size", "--schedule-group", "^(skin.)_", "--schedule-rounds", "3"
        self.assertEqual(self.tune(*flags, "--check"), 0)
        self.assertIn("▶ 묶음마다 큰 원본부터 (--schedule-by size · 묶음 2개): 1에포크 768² 차례 3번 중 3번이", self.out)
        self.assertIn("512² 이하 1장", self.out)
        self.assertEqual(self.tune(), 0)
        script = (self.work / "train.sh").read_text()
        self.assertIn("--schedule-by size --schedule-group '^(skin.)_' --schedule-rounds 3", script)
        with self.assertRaises(SystemExit), patch("sys.stderr"):
            self.tune("--schedule-by", "turn")
        self.assertEqual(self.tune("--change-fixed", "--schedule-group", "^x", "--check", "--name", "b"), 2)
        self.assertIn("has no group for", self.out)

    def test_other_resolutions_are_caught(self):
        self.assertEqual(self.tune(side=512), 1)
        self.assertIn("768²가 아니라 512² 면적으로", self.out)
        self.assertFalse((self.work / "train.sh").exists())

    def test_fixed_values_reach_training(self):
        self.tune("--lr", "0.0002", "--seed", "7", "--alpha", "16", "--save-every-steps", "700", "--background", "white")
        script = (self.work / "train.sh").read_text()
        for text in ("--rank 64", "--lr 0.0002", "--seed 7", "--alpha 16", "--save-every-steps 700", "--background white"):
            self.assertIn(text, script)
        self.assertIn("고정한 값: `schedule 512:75%,768:25%`, `rank 64`", self.out)

    def test_samples_reach_the_largest_size(self):
        self.tune()
        sizes = []
        for path in sorted(self.work.glob("images*/*.png")):
            with Image.open(path) as image:
                sizes.append(image.size)
        # Narrowest to widest. 300x300 cannot show the speed of 768.
        self.assertEqual(sorted(sizes), [(700, 1200), (800, 800), (1200, 700), (1600, 500)])

    def test_code_first(self):
        self.assertNotIn("--code-first", self.tune_script())
        for work in self.runs.glob("tune*"):
            shutil.rmtree(work)
        self.assertEqual(self.tune("--code-first", "--check"), 2)  # No caption has a code.
        (self.images / "5.txt").write_bytes("artist, 가, 003393".encode("cp949"))
        self.assertEqual(self.tune("--code-first", "--check"), 2)
        self.assertIn("UTF-8이 아닌 캡션 파일 1개", self.out)
        (self.images / "5.txt").write_text("artist, ann, 003393, hat")  # The smallest picture.
        script = self.tune_script()  # The choice is fixed.
        self.assertIn(" --code-first ", script)
        self.assertIn("스킨코드가 있는 캡션 1개, 그중 작가 이름 바로 뒤로 옮겨 읽는 캡션 1개", self.out)
        self.assertNotIn("ann", self.out)
        copied = [p.read_text() for p in self.work.glob("images*/*.txt")]
        self.assertEqual((len(copied), copied.count("artist, ann, 003393, hat")), (4, 1))
        saved = [c["argv"] for c in self.calls if "--save-every-steps" in c["argv"]][-1]
        self.assertIn("--code-first", saved)
        calls = self.calls[-len(self.calls) // 2:]  # Of the second run. One without it would miss the others' text caches.
        self.assertTrue(all(c["argv"].count("--code-first") == 1 for c in calls), [c["argv"] for c in calls])
        self.assertEqual(script.count("--code-first"), 1)
        with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
            tune.options(["--no-code-first"], self.runs)
        self.assertFalse(tune.options(["--no-code-first", "--change-fixed"], self.runs).code_first)

    def test_even_noise(self):
        self.assertNotIn("--even-noise", self.tune_script())
        self.assertIn("`even-noise 끔`", (self.work / "report.md").read_text())
        self.assertFalse(any("--even-noise" in c["argv"] for c in self.calls))
        with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
            tune.options(["--even-noise", "--noise-levels", "sigmoid"], self.runs)
        for work in self.runs.glob("tune*"):
            shutil.rmtree(work)
        Path(str(self.fake) + ".log").unlink()
        self.assertEqual(self.tune("--even-noise"), 0)
        script = (self.work / "train.sh").read_text()
        self.assertEqual(script.count(" --noise-levels pretrain --even-noise "), 1)
        self.assertEqual(script.count("--even-noise"), 1)
        # The runs that save and resume train with it. Those that only time steps do not: they give no noise levels.
        saved = [c["argv"] for c in self.calls if "--audit" not in c["argv"]]
        self.assertEqual((len(saved), [c.count("--even-noise") for c in saved]), (2, [1, 1]))
        self.assertFalse(any("--even-noise" in c["argv"] for c in self.calls if "--audit" in c["argv"]))
        self.assertIn("`even-noise True`", (self.work / "report.md").read_text())
        self.assertIn("--even-noise", self.tune_script())  # The choice is fixed.
        with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
            tune.options(["--no-even-noise"], self.runs)
        self.assertFalse(tune.options(["--no-even-noise", "--change-fixed"], self.runs).even_noise)

    def tune_script(self):
        self.assertEqual(self.tune(), 0)
        return (self.work / "train.sh").read_text()

    def test_lossy_needs_permission_and_a_gain(self):
        self.tune("--allow-lossy")
        self.assertEqual(self.report["picked"]["pick"], "fp8dense")
        self.assertIn("--gb206 linear8-dense", (self.work / "train.sh").read_text())

    def test_small_lossy_gain_is_not_worth_it(self):
        slow = {**SECONDS, "linear8-dense": {"512": 4.8, "768": 9.5}, "linear8-pack": {"512": 5, "768": 10}}
        self.tune("--allow-lossy", seconds=slow)
        self.assertEqual(self.report["picked"]["pick"], "bigvram")

    def test_wrong_results_are_rejected(self):
        self.tune(state={"bigvram": "different"})
        self.assertEqual(self.report["picked"]["pick"], "boost")
        self.assertIn("bigvram", self.report["picked"]["rejected"])

    def test_failures(self):
        self.tune(fail=[["linear8-dense", "768"], ["stock", "768"]])
        self.assertEqual(self.report["picked"]["pick"], "bigvram")
        self.assertIn("out of memory", self.report["picked"]["rejected"]["fp8dense"])
        self.assertIn("bigvram", self.report["picked"]["unverified"])
        self.assertIn("대조 못 함", self.out)

    def test_nothing_starts_after_a_failed_save(self):
        self.assertEqual(self.tune("--go", "--max-hours", "9", save_fails=True), 1)
        self.assertIn("저장 시험 실패", self.out)
        self.assertFalse((self.work / "train.sh").exists())
        self.assertFalse((self.runs / "style1").exists())

    def test_go_respects_the_budget(self):
        process = patch.object(subprocess.Popen, "__del__", lambda self: None)  # Training outlives the tuner.
        with process, patch.object(tune, "needs", lambda a, images, done=0: ([dict(size=s, steps=5000, cached=10) for s in (512, 768)], 0, 0)):
            self.assertEqual(self.tune("--go", "--max-hours", "1"), 3)
            self.assertFalse((self.runs / "style1").exists())
            self.assertEqual(self.tune("--go", "--max-hours", "100", "--name", "style2"), 0)
        os.wait()
        self.assertTrue((self.runs / "style2/moss_lora.safetensors").is_file())
        with self.assertRaises(SystemExit), patch("sys.stderr"):
            tune.options(["--schedule", "512", "--go"])

    def test_go_weighs_the_first_short_epoch(self):
        # train.sh trains up to the first stop, so --max-hours is weighed against that; --continue --go against the next one.
        flags = "--schedule-rounds", "2", "--epochs", "2", "--stop-every-rounds", "1"
        process = patch.object(subprocess.Popen, "__del__", lambda self: None)
        rows = lambda a, images, done=0: ([dict(size=s, steps=5000, cached=0) for s in (512, 768)], 0, 0)
        with process, patch.object(tune, "needs", rows):  # 41.7 hours in all, 10.4 up to each stop
            self.assertEqual(self.tune(*flags, "--go", "--max-hours", "20"), 0, self.out)
            os.wait()
            self.assertTrue((self.runs / "style1/stopped.json").is_file())
            self.assertEqual(self.tune(*flags, "--continue", "--go", "--max-hours", "5"), 3)
            self.assertIn("짧은 에포크 하나에 예상 10.4시간", self.out)
            self.assertFalse((self.runs / "style1_e02").exists())
            self.assertEqual(self.tune(*flags, "--continue", "--go", "--max-hours", "20"), 0, self.out)
            os.wait()
        self.assertTrue((self.runs / "style1_e02/stopped.json").is_file())

    def test_resume_failure_is_reported(self):
        self.assertEqual(self.tune(resume_fails=True), 0)
        self.assertIn("중단 후 재개: 실패", self.out)

    def test_server_problems_stop_before_any_run(self):
        for change, text in (({"sms": 94}, "188"), ({"mig.mode.current": "Enabled"}, "MIG"), ({"sm": [9, 0]}, "지원하지 않는")):
            with self.subTest(text):
                self.card = CARD | change
                self.assertEqual(self.tune(), 2)
                self.assertIn(text, self.out)
        self.card = dict(CARD)
        with patch.dict(os.environ, MOSS_LAZY_KEEP="0.5"):
            self.assertEqual(self.tune(), 2)
        self.assertIn("MOSS_LAZY_KEEP", self.out)
        self.card = CARD | {"power.limit": "300.00"}
        with patch("tune.shutil.disk_usage", return_value=shutil._ntuple_diskusage(1, 1, 0)):
            self.assertEqual(self.tune(), 2)
        self.assertIn("디스크", self.out)
        self.assertIn("300.00W", self.out)
        self.assertEqual(self.calls, [])

    def test_dataset_problems(self):
        Image.new("RGBA", (900, 900)).save(self.images / "clear.png")
        self.assertEqual(self.tune("--check"), 0)
        self.assertIn("투명도가 있는 이미지 1장", self.out)
        self.assertIn("캡션이 없는 이미지: 1개", self.out)
        self.assertIn("768²보다 작은 이미지 1장", self.out)
        Image.new("1", (15344, 15704)).save(self.images / "huge.png")  # Above Pillow's default limit.
        self.assertEqual(self.tune("--check"), 0)
        self.assertNotIn("열 수 없는", self.out)
        (self.images / "bad.png").write_text("no")
        Image.new("RGB", (900, 900)).save(self.images / "0.jpg")
        self.assertEqual(self.tune("--check"), 2)
        self.assertIn("열 수 없는", self.out)
        self.assertIn("같은 이름", self.out)

    def test_needs(self):
        a = tune.options(["--schedule", "2560:3,3072:1", "--rank", "512"])
        images = [dict(path=f"/a/{i}", size=(4000, 4000), repeats=1, settings={}) for i in range(10000)]
        rows, cache, saves = tune.needs(a, images)
        self.assertEqual([(r["steps"], r["cached"]) for r in rows], [(7500, 7500), (2500, 2500)])
        self.assertAlmostEqual(cache / 1e9, 7500 * 13.1e-3 + 2500 * 18.9e-3 + 20, delta=1)
        # 10,000 steps saved every 400 steps, two more LoRA files and three states.
        self.assertAlmostEqual(saves / 1e9, 27 * 2.4 + 42, delta=0.1)
        a.save_every_steps = 1000
        self.assertAlmostEqual(tune.needs(a, images)[2] / 1e9, 12 * 2.4 + 42, delta=0.1)
        a.epochs = 4
        self.assertEqual([r["cached"] for r in tune.needs(a, images)[0]], [10000, 10000])


if __name__ == "__main__":
    unittest.main()
