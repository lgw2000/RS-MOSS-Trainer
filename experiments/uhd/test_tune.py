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
    print(json.dumps(dict(argv=argv, kind=kind, limit=os.getenv("MOSS_LIMIT"), cached=os.environ["MOSS_CACHED"])), file=f)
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
    if a.save_every_steps:
        for s in range(a.save_every_steps, steps + 1, a.save_every_steps)[-2:]:
            (a.output / f"moss_lora-step{{s:08d}}-state").mkdir()
    header = json.dumps(dict(__metadata__=dict(time=str(time.time())), w=dict(dtype="U8", shape=[2], data_offsets=[0, 2]))).encode()
    (a.output / "moss_lora.safetensors").write_bytes(struct.pack("<Q", len(header)) + header + b"ok")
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
        self.assertEqual(self.tune("--check"), 2)  # The name is taken now.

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
        with process, patch.object(tune, "needs", lambda a, images: ([dict(size=s, steps=5000, cached=10) for s in (512, 768)], 0, 0)):
            self.assertEqual(self.tune("--go", "--max-hours", "1"), 3)
            self.assertFalse((self.runs / "style1").exists())
            self.assertEqual(self.tune("--go", "--max-hours", "100", "--name", "style2"), 0)
        os.wait()
        self.assertTrue((self.runs / "style2/moss_lora.safetensors").is_file())
        with self.assertRaises(SystemExit), patch("sys.stderr"):
            tune.options(["--schedule", "512", "--go"])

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
