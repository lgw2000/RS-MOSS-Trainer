"""Check this server, time every usable speed option on your own images, and write the best training command.

Settings that keep results bit-identical are compared with the stock trainer and chosen by
speed. Lossy ones are timed too, but only chosen with --allow-lossy.

Training values given on the command line are the user's choices. They are kept in
$MOSS_RUNS/fixed.json, apply to every later run, and never change without --change-fixed.
"""

import argparse
from collections import defaultdict
from datetime import datetime
import json
import math
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import sys
import tomllib

from rs_moss import prefetch
from rs_moss.captions import count as count_codes, has_code, read as read_caption
from rs_moss.focus import read as read_masks
from rs_moss import segments
from rs_moss.schedule import Plan, grouping, listing, parse

ROOT = Path(__file__).resolve().parent
SUFFIXES = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}
LOSSY_GAIN = 0.10
RESEARCH_RAM = 12 << 10  # MiB of system RAM for programs run alongside training (rs_moss.alongside), with --leave-vram.
RESEARCH_FLOOR = 12 << 10  # MiB that rs_moss.alongside keeps available (its --floor): a program is stopped below it.
STATE_BYTES, LORA_BYTES = 14e9, 2.4e9  # One resumable state and one LoRA file at rank 512.
MODELS = ("diffusion_models/moss_image_base_bf16.safetensors", "text_encoders/qwen3.5_9b_int8_convrot.safetensors",
          "vae/flux2-vae.safetensors")


# Everything else on the command line is a training choice.
RUN_ONLY = {"name", "gpu", "check", "go", "max_hours", "change_fixed", "continue_run"}
# What --continue may change between short epochs: how fast it runs, and how often it saves. Everything else is the run
# that was tested and began. The saved state refuses another schedule, seed, --focus, --code-first, --even-noise or
# rate, and another rank, alpha, epoch count, background or noise kind would no longer be that run.
MAY_CHANGE = {"allow_lossy", "leave_vram", "save_every_steps"}
# The CPU checks of resuming and of short epochs. --continue runs them when the training code changed since train.sh was
# written (rs_moss.segments.code_digest), and writes nothing if one fails.
CHECKS = (["check_midrun.py"], ["test_segments.py"])


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--schedule", metavar="PLAN", help="Such as 2560:75%%,3072:25%%")
    p.add_argument("--schedule-by", choices=("turn", "size"), default="turn", help="See train.py --help")
    p.add_argument("--schedule-group", metavar="RULE")
    p.add_argument("--schedule-rounds", type=int, default=1, metavar="N")
    p.add_argument("--lr-fall-rounds", type=int, default=0, metavar="N", help="See train.py --help. 0 keeps the rate constant")
    p.add_argument("--focus", metavar="FOLDER", help="Masks from focus.py. Off by default")
    p.add_argument("--focus-weight", type=float, default=3.0, metavar="W")
    p.add_argument("--focus-lines", type=float, default=5.0, metavar="W")
    p.add_argument("--focus-below", type=float, default=1.0, metavar="LEVEL")
    p.add_argument("--code-first", action=argparse.BooleanOptionalAction, default=False, help="See train.py --help")
    p.add_argument("--rank", type=int, default=512)
    p.add_argument("--alpha", type=float)
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--noise-levels", choices=("sigmoid", "pretrain"), default="pretrain")
    p.add_argument("--even-noise", action=argparse.BooleanOptionalAction, default=False, help="See train.py --help. Off by default")
    p.add_argument("--background", metavar="COLOUR")
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--save-every-steps", type=int, metavar="N", help="Default: about once an hour")
    p.add_argument("--stop-every-rounds", type=int, default=0, metavar="N",
                   help="Short epochs: stop when every Nth of all rounds ends, for a pause. Running train.sh again continues. "
                        "0 never stops. The results do not change")
    p.add_argument("--leave-vram", type=int, metavar="GiB",
                   help="VRAM to leave free during training for other work, such as research runs. The trainer is capped below "
                        "it and sends the activations that no longer fit to system RAM. --big-vram and the stock trainer are "
                        "then measured for comparison only, never chosen. 0 leaves nothing but still keeps --big-vram out. "
                        "Not given: --big-vram may be chosen. The results do not change")
    p.add_argument("--name", default="style1", help="Name of the training run")
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--allow-lossy", action=argparse.BooleanOptionalAction, default=False,
                   help=f"Choose 8-bit matrix products if they save at least {LOSSY_GAIN:.0%}%")
    p.add_argument("--check", action="store_true", help="Only check the server and the dataset")
    p.add_argument("--go", action="store_true", help="Start training in the background when every test passes")
    p.add_argument("--max-hours", type=float,
                   help="Required by --go. Do not start if the estimate is longer: the caches and the whole training, or with "
                        "--stop-every-rounds the caches and the first short epoch, which is all that train.sh starts "
                        "(with --continue the next short epoch)")
    p.add_argument("--continue", dest="continue_run", action="store_true",
                   help="For a run of short epochs that has stopped: write its train.sh again with the speed option its test "
                        "chose (its 8-bit one with --allow-lossy), the VRAM left and the save interval given now. No test runs "
                        "again. Every other training value must be the one the run began with. A new value is fixed once "
                        "this has worked")
    p.add_argument("--change-fixed", action="store_true",
                   help="Replace fixed values with the ones given now. Only when the user asked for the change")
    return p


def options(argv=None, runs=None):
    """Parse, then apply and update the user's fixed values."""
    p, only_given = parser(), parser()
    a = p.parse_args(argv)
    for action in only_given._actions:
        action.default = argparse.SUPPRESS
    given = {k: v for k, v in vars(only_given.parse_args(argv)).items() if k not in RUN_ONLY}
    path = runs / "fixed.json" if runs else None
    a.fixed = json.loads(path.read_text()) if path and path.is_file() else {}
    for key, value in given.items():
        old = a.fixed.get(key, value)
        try:
            same = alike(key, old, value)
        except ValueError as exc:
            p.error(f"--schedule: {exc}")
        if not same and not a.change_fixed:
            p.error(f"--{key.replace('_', '-')} is fixed at {old} by the user, not {value}. "
                    "Ask the user before using --change-fixed")
    a.fixed |= given
    vars(a).update(a.fixed)
    if not a.schedule:
        p.error("--schedule is required the first time")
    try:
        a.entries = parse(a.schedule)
    except ValueError as exc:
        p.error(f"--schedule: {exc}")
    if a.schedule_group and a.schedule_by != "size":
        p.error("--schedule-group needs --schedule-by size")
    try:
        grouping(a.schedule_group)
    except (OSError, ValueError) as exc:
        p.error(f"--schedule-group: {exc}")
    if not 0 <= a.lr_fall_rounds < a.schedule_rounds * a.epochs:
        p.error("--lr-fall-rounds must be below --schedule-rounds times --epochs")
    if a.leave_vram is not None and (a.leave_vram < 0 or 0 < a.leave_vram < 4):
        p.error("--leave-vram: 0, or 4 or more (two CUDA contexts take 2 GiB of what is left)")
    if not 0 <= a.stop_every_rounds < a.schedule_rounds * a.epochs:
        p.error("--stop-every-rounds must be below --schedule-rounds times --epochs")
    if not all(0 < w < float("inf") for w in (a.focus_weight, a.focus_lines)) or not 0 < a.focus_below <= 1:
        p.error("--focus-weight and --focus-lines must be positive, and --focus-below above 0 and at most 1")
    if a.focus:
        try:
            read_masks(a.focus)
        except (OSError, ValueError) as exc:
            p.error(f"--focus: {exc}")
    if a.even_noise and a.noise_levels != "pretrain":
        p.error("--even-noise needs --noise-levels pretrain")
    if a.go and not a.max_hours:
        p.error("--go needs --max-hours")
    if a.continue_run and (a.check or not a.stop_every_rounds):
        p.error("--continue is for runs of --stop-every-rounds, and not with --check")
    if min(a.rank, a.epochs, a.schedule_rounds, a.save_every_steps or 1) < 1 or a.lr <= 0 or a.alpha is not None and a.alpha <= 0:
        p.error("--rank, --alpha, --epochs, --lr, --schedule-rounds and --save-every-steps must be positive")
    if not (a.name.isascii() and a.name.replace("_", "").isalnum() and a.name == a.name.lower()):
        p.error("--name: use lowercase letters, digits and _")
    if a.name.startswith("tune"):
        p.error("--name: names starting with tune are the test folders' (tune…), which may be deleted")
    if re.search(r"_e\d\d[a-z]?$", a.name):
        p.error("--name: _e and two digits at the end name the runs of short epochs")
    a.fixed_path = path
    a.taken = [str(x) for x in segments.taken(runs, ROOT / "logs", a.name)] if runs else []
    if a.continue_run and not a.taken:
        p.error(f"--continue: no run of --name {a.name} has started. Run the whole test without --continue")
    if a.taken and not a.continue_run and not a.check:  # Before anything is fixed: a refused call changes nothing
        p.error(f"--name {a.name} already has runs ({', '.join(a.taken[:3])}). To go on with other values, add --continue to "
                "the same command. For a new training, choose another --name. No value was fixed")
    if path and not a.continue_run and not a.taken:  # --continue fixes its values once train.sh is written.
        stale(runs, a)
        write_fixed(a)
    return a


def alike(key, old, new):
    """Whether two values given for a training option are the same choice: a mixture written another way, a folder or a
    listing written as another path."""
    if old == new:
        return True
    if key == "schedule" and old and new:
        return parse(old) == parse(new)
    if (key == "focus" or key == "schedule_group" and str(old).endswith(".json") and str(new).endswith(".json")) and old and new:
        return Path(old).resolve() == Path(new).resolve()
    return False


def stale(runs, a):
    """Before new fixed values: train.sh and run.json of tests whose run never began and whose values are no longer the
    fixed ones go, so that nothing is left to start with them. fixed.json applies to every name in MOSS_RUNS."""
    default = {x.dest: x.default for x in parser()._actions}
    for record in sorted(runs.glob("*.run.json")):
        name = record.name[:-len(".run.json")]
        if segments.taken(runs, ROOT / "logs", name):  # Began: --continue keeps it to the values it began with
            continue
        try:
            start = json.loads(record.read_text())["values"]
            changed = [k for k, v in a.fixed.items() if k in default and not alike(k, start.get(k, default[k]), v)]
        except (OSError, ValueError, KeyError, TypeError):
            changed = ["?"]
        if changed:
            for old in (runs / f"{name}.train.sh", record):
                old.unlink(missing_ok=True)
            print(f"{name}.train.sh와 {name}.run.json을 지웠습니다: 이 이름의 학습은 시작하지 않았고, 테스트한 값이 지금 고정한 값과 다릅니다"
                  f"({', '.join('--' + k.replace('_', '-') for k in changed)}). 테스트를 다시 하면 새로 씁니다")


def frozen(a):
    """The training values a run of short epochs keeps from its test to its end."""
    return {k: v for k, v in tested(a).items() if k not in MAY_CHANGE}


def tested(a):
    """Every training value of a test, the ones --continue may change as well."""
    keys = {x.dest for x in parser()._actions} - RUN_ONLY - {"help"}
    return {k: getattr(a, k) for k in sorted(keys)}


def identity(a):
    """What train.py knows --schedule-group and --focus by, and refuses others of on resume (in Plan.text and
    Focus.text): the listing's and the masks' contents, not their paths."""
    from rs_moss.focus import digest

    return dict(schedule_group=listing(a.schedule_group) if a.schedule_by == "size" else None,
                focus=digest(read_masks(a.focus)) if a.focus else None)


def write_fixed(a):
    a.fixed_path.write_text(json.dumps(a.fixed, indent=1) + "\n")


def running():
    """Whether run.sh holds its lock (logs/run.lock): a training run or a test is going on."""
    import fcntl
    (ROOT / "logs").mkdir(exist_ok=True)
    with open(ROOT / "logs" / "run.lock", "a") as f:
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return True
        fcntl.flock(f, fcntl.LOCK_UN)
    return False


def choices(a):
    """Training options shared by the tests and the real run."""
    return ["--rank", str(a.rank), "--lr", str(a.lr), "--seed", str(a.seed), *(["--alpha", str(a.alpha)] if a.alpha else []),
            *(["--background", a.background] if a.background else []),
            # In every test run as well: their text caches must hold the same order.
            *(["--code-first"] if a.code_first else [])]


def noise(a):
    """Not for the audits: they time and compare steps, whatever the noise level."""
    return ["--noise-levels", a.noise_levels, *(["--even-noise"] if a.even_noise else [])]


def order(a):
    return ["--schedule-by", a.schedule_by, *(["--schedule-group", a.schedule_group] if a.schedule_group else []),
            *(["--schedule-rounds", str(a.schedule_rounds)] if a.schedule_rounds > 1 else []),
            *(["--lr-fall-rounds", str(a.lr_fall_rounds)] if a.lr_fall_rounds else []),
            *(["--focus", str(Path(a.focus).resolve()), *focus(a)] if a.focus else [])]


def focus(a):
    return ["--focus-weight", str(a.focus_weight), "--focus-lines", str(a.focus_lines), "--focus-below", str(a.focus_below)]


def device(gpu):
    """Facts about the card. torch runs in another process so that no VRAM stays in use here."""
    fields = ("name", "uuid", "memory.total", "memory.free", "power.limit", "power.max_limit", "mig.mode.current", "driver_version")
    line = subprocess.check_output(
        ["nvidia-smi", "-i", str(gpu), "--query-gpu=" + ",".join(fields), "--format=csv,noheader,nounits"], text=True)
    facts = dict(zip(fields, (x.strip() for x in line.strip().split(","))))
    code = ("import torch,json;d=torch.cuda.get_device_properties(0);"
            "print(json.dumps(dict(sms=d.multi_processor_count,sm=[d.major,d.minor],vram=d.total_memory>>20)))")
    out = subprocess.check_output([sys.executable, "-c", code], text=True,
                                  env={**os.environ, "CUDA_VISIBLE_DEVICES": facts["uuid"]})
    return facts | json.loads(out.splitlines()[-1])


def scan(path):
    """Every training image with its size, transparency and dataset options."""
    from PIL import Image

    Image.MAX_IMAGE_PIXELS = None  # As in train.py.
    spec = tomllib.loads(path.read_text())
    general, images, notes = spec.get("general", {}), [], defaultdict(list)
    for block in spec["datasets"]:
        for number, subset in enumerate(block["subsets"]):
            settings = {k: v for x in (general, block, subset) for k, v in x.items() if not isinstance(v, (dict, list))}
            folder = Path(subset["image_dir"])
            if not folder.is_absolute():
                notes["relative"].append(folder)
            files = sorted(f for f in folder.iterdir() if f.suffix.lower() in SUFFIXES)
            seen = {}
            for f in files:
                try:
                    with Image.open(f) as image:
                        size, alpha = image.size, "A" in image.getbands() or "transparency" in image.info
                except (OSError, Image.DecompressionBombError):
                    notes["broken"].append(f)
                    continue
                if f.stem in seen:
                    notes["same_name"].append(f)
                seen[f.stem] = f
                caption = f.with_suffix(settings.get("caption_extension", ".caption"))
                if not caption.is_file():
                    notes["no_caption"].append(f)
                images.append(dict(path=f, caption=caption, size=size, alpha=alpha, settings=settings,
                                   subset=(id(block), number), repeats=settings.get("num_repeats", 1)))
            if any(folder.glob("*_mosstile*.npz")):
                notes["cached"].append(folder)
            if not os.access(folder, os.W_OK):
                notes["read_only"].append(folder)
    return images, notes


def arranged(a, images, by):
    plan = Plan(a.schedule, a.epochs, a.seed, by, a.schedule_group if by == "size" else None)
    plan.arrange({str(i["path"]): (i["repeats"], i["size"]) for i in images})
    return plan


def planned(a, images):
    """The plan train.py follows, rounds and all."""
    plan = Plan(a.schedule, a.epochs, a.seed, a.schedule_by, a.schedule_group if a.schedule_by == "size" else None, a.schedule_rounds)
    plan.arrange({str(i["path"]): (i["repeats"], i["size"]) for i in images})
    return plan


def short_epochs(a, images):
    """[(step, rounds done)] where the runs of --stop-every-rounds stop, as train.py works them out."""
    return planned(a, images).stops(a.stop_every_rounds) if a.stop_every_rounds else []


def longest(a, images):
    """Steps of the longest short epoch: the most one run of train.sh trains."""
    plan = planned(a, images)
    ends = [s for s, _ in plan.stops(a.stop_every_rounds)] if a.stop_every_rounds else []
    ends.append(len(plan) * a.epochs)
    return max(end - start for start, end in zip([0] + ends[:-1], ends))


def compare_orders(a, images):
    """How often the highest resolution really shows more than the next one, for both ways to hand it out."""
    if len(a.entries) < 2:
        return []
    ranks = sorted(range(len(a.entries)), key=lambda e: a.entries[e][0])
    below, top = a.entries[ranks[-2]][0], a.entries[ranks[-1]][0]
    area = {str(i["path"]): math.prod(i["size"]) for i in images}
    lines = [f"원본 크기: {below}² 이하 {sum(x <= below**2 for x in area.values())}장, "
             f"그 위로 {top}² 미만 {sum(below**2 < x < top**2 for x in area.values())}장, "
             f"{top}² 이상 {sum(x >= top**2 for x in area.values())}장"]
    for by, name in (("turn", "모든 이미지가 돌아가며"), ("size", "묶음마다 큰 원본부터")):
        plan = arranged(a, images, by)
        given = [area[plan.items[i][0]] for i in range(len(plan)) if plan.entry(0, i) == ranks[-1]]
        groups = f" · 묶음 {len(plan.groups)}개" if by == "size" else ""
        lines.append(f"{'▶' if by == a.schedule_by else ' '} {name} (--schedule-by {by}{groups}): 1에포크 {top}² 차례 {len(given)}번 중 "
                     f"{sum(x > below**2 for x in given)}번이 {below}²보다 크게 학습됨")
    return lines


def needs(a, images, done=0):
    """Images trained per epoch and cached in total at each resolution, and bytes of disk: the caches, and the saves
    still to come after step `done`."""
    plan, by_path = arranged(a, images, a.schedule_by), {str(i["path"]): i for i in images}
    steps, rows, disk = len(plan), [], 0
    for number, (size, weight) in enumerate(a.entries):
        used = plan.used(number)
        # FP32 latents take 2 bytes per pixel, masks another 4.
        disk += sum((6 if i["settings"].get("alpha_mask") else 2) * min(size**2, math.prod(i["size"]))
                    for i in (by_path[p] for p in used))
        rows.append(dict(size=size, steps=steps * weight / len(plan.slots), cached=len(used)))
    # Text features, LoRA files and resumable states.
    # Saves come about hourly, every 400-600 steps at 2560-3072. The step time is not measured yet, so take 400.
    files = max(0, steps * a.epochs - done) / (a.save_every_steps or 400) + 2
    # Each short epoch leaves the LoRA and the state it stopped at, for the next one and for comparisons from there.
    # All of them stay unless the user lets older ones go.
    stops = sum(step > done for step, _ in short_epochs(a, images)) + len(epoch_ends(a, images, done))
    return rows, disk + len(images) * 2e6, a.rank / 512 * ((files + stops) * LORA_BYTES + (3 + stops) * STATE_BYTES)


def epoch_ends(a, images, done=0):
    """Steps after `done` where sd-scripts saves a LoRA and a state of its own (moss_lora-000001-state, ...): the end of
    every epoch but the last, unless a short epoch stops at that very step (the stop comes first)."""
    steps = len(planned(a, images))
    stops = {s for s, _ in short_epochs(a, images)}
    return [e * steps for e in range(1, a.epochs) if e * steps > done and e * steps not in stops]


def crossing(a, images):
    """The most epoch-end saves inside one short epoch: --stop-every-rounds that does not divide --schedule-rounds."""
    ends = [s for s, _ in short_epochs(a, images)]
    inner = epoch_ends(a, images)
    return max(sum(start < x < end for x in inner) for start, end in zip([0] + ends, ends + [math.inf]))


def check(a, gpu, models, runs):
    """(problems that stop, warnings, images)."""
    from rs_moss.ada.roomy import host_budget
    from rs_moss.staging import available

    stop, warn, images = [], [], []
    if gpu["sm"] not in ([12, 0], [8, 9]):
        stop.append(f"지원하지 않는 GPU입니다: {gpu['name']} (SM {gpu['sm'][0]}.{gpu['sm'][1]})")
    if gpu["mig.mode.current"] == "Enabled":
        stop.append("MIG가 켜져 있습니다. GPU 한 장을 통째로 쓰는 상품인지 확인하세요")
    if "PRO 6000" in gpu["name"] and gpu["sms"] != 188:
        stop.append(f"코어 묶음(SM)이 188개가 아니라 {gpu['sms']}개입니다. GPU 일부만 받은 것 같습니다")
    if float(gpu["memory.free"]) < 0.95 * float(gpu["memory.total"]):
        warn.append(f"다른 프로그램이 VRAM을 쓰고 있습니다 (빈 공간 {gpu['memory.free']} MiB)")
    try:
        if float(gpu["power.limit"]) < 0.9 * float(gpu["power.max_limit"]):
            warn.append(f"전력 제한이 {gpu['power.limit']}W로 낮습니다 (최대 {gpu['power.max_limit']}W)")
    except ValueError:
        pass
    if lazy := sorted(k for k in os.environ if k.startswith("MOSS_LAZY_")):
        stop.append(f"{', '.join(lazy)}이 켜져 있습니다. 학습을 망가뜨리는 실험 옵션입니다(LAZY.md). unset하고 다시 실행하세요")
    for name in (".runtime/revision", "rs_moss/build/kv.so", "rs_moss/build/ada_dstream.so"):
        if not (ROOT / name).is_file():
            stop.append(f"{name}이 없습니다. bash setup.sh를 실행하세요")
    tokenizer = Path(os.getenv("MOSS_TOKENIZER", models / "tokenizer"))
    for path in (*(models / m for m in MODELS), tokenizer):
        if not path.exists():
            stop.append(f"모델 파일이 없습니다: {path}")
    ram, leave = available() >> 20, a.leave_vram or 0
    want = host_budget(a.rank) + 1024 * leave + 28000 + (RESEARCH_RAM + RESEARCH_FLOOR if leave else 0)
    if ram < 28000:
        stop.append(f"시스템 RAM이 부족합니다: {ram} MiB (최소 28,000)")
    elif ram < want:
        warn.append(f"RAM 여유가 {ram:,} MiB입니다. 랭크 {a.rank}" + (f", 연구용 VRAM {leave} GiB, 함께 돌리는 연구 프로그램 RAM {RESEARCH_RAM >> 10} GiB와 "
                                                                     f"그 감시가 남겨 두는 {RESEARCH_FLOOR >> 10} GiB" if leave else "")
                    + f"이면 {want:,} MiB를 권합니다. 모자라면 3072²에서 재계산으로 느려지고" + (", 연구 프로그램은 일찍 멈춥니다" if leave else "니다"))
    if leave and gpu["vram"] - 1024 * leave < 40 << 10:
        stop.append(f"--leave-vram {leave}: 학습에 남는 VRAM이 40 GiB보다 적습니다")
    a.resume_state, a.cache_share = None, 1
    if a.taken:  # --continue, or --check of a training that has begun (options() refuses anything else)
        if running():  # Not even a look at the chain: the live run's folder is not done being written, and RAM and
            # VRAM hold the trainer
            stop.append("학습이나 테스트가 지금 돌고 있습니다(logs/run.lock이 잠겨 있음). 지금 짧은 에포크가 멈춘 뒤에 "
                        + ("--continue를 하세요" if a.continue_run else "점검하세요"))
        elif a.stop_every_rounds:
            try:
                _, a.resume_state, _ = segments.following(runs, ROOT / "logs", a.name)
            except segments.Finished as done:
                stop.append(f"학습이 이미 끝났습니다: {done}")
            except RuntimeError as exc:
                stop.append(f"이어서 학습할 수 없습니다: {exc}")
        if not a.continue_run:
            warn.append(f"이미 시작한 학습의 이름입니다({', '.join(a.taken[:3])}). 점검만 했고 고정 값은 바꾸지 않았습니다. "
                        "값을 바꿔 이어 가려면 --check 없이 --continue를 붙이세요")
    config = runs / "custom.toml"
    if not config.is_file():
        stop.append(f"데이터 설정이 없습니다: {config} (examples/style-2560.toml을 복사해 고치세요)")
        return stop, warn, images
    try:
        images, notes = scan(config)
    except (OSError, KeyError, tomllib.TOMLDecodeError) as exc:
        stop.append(f"데이터 설정을 읽지 못했습니다: {exc!r}")
        return stop, warn, images

    def tell(where, key, text):
        if notes[key]:
            where.append(f"{text}: {len(notes[key])}개, 예) {notes[key][0]}")

    tell(stop, "relative", "image_dir가 절대 경로가 아닙니다")
    tell(stop, "broken", "열 수 없는 이미지")
    tell(stop, "same_name", "확장자만 다른 같은 이름의 이미지 (캡션과 캐시가 섞임)")
    tell(stop, "read_only", "캐시를 쓸 수 없는 폴더")
    tell(warn, "no_caption", "캡션이 없는 이미지")
    if not images:
        stop.append("이미지가 없습니다")
        return stop, warn, images
    if a.background:
        tell(warn, "cached", "캐시가 이미 있는 폴더 (--background 없이 만든 캐시면 지우고 다시 만드세요)")
    clear = sum(i["alpha"] for i in images)
    if clear and not a.background:
        warn.append(f"투명도가 있는 이미지 {clear}장. 투명한 자리에 숨은 색이 학습됩니다. --background white를 권합니다")
    top = max(size for size, _ in a.entries)
    small = sum(math.prod(i["size"]) < 0.9 * top**2 for i in images)
    if small:
        warn.append(f"{top}²보다 작은 이미지 {small}장. 키우지 않고 원래 크기로 학습합니다")
    try:
        _, cache, saves = needs(a, images, int(a.resume_state.name[14:22]) if a.resume_state else 0)
    except ValueError as exc:
        stop.append(str(exc))
        return stop, warn, images
    if a.resume_state:
        cache, a.cache_share = 0, 0  # Written before the first step of the first short epoch, so all there once a state exists.
    elif a.taken:  # Cut off before its first save: part of the caches may be there already
        whole = cache
        cache = max(0, cache - sum(f.stat().st_size for d in {i["path"].parent for i in images} for f in d.glob("*_mosstile*.npz")))
        a.cache_share = cache / whole if whole else 0
    if a.focus and not (marked := len({str(i["path"]) for i in images} & read_masks(a.focus).keys())):
        stop.append(f"--focus 폴더에 이 이미지들의 마스크가 없습니다: {a.focus}")
    elif a.focus:
        warn.append(f"이미지 {marked}장의 피부 표시에서 오차를 {a.focus_weight:g}배, 핏줄 표시에서 {a.focus_lines:g}배로 셉니다" + (f" (노이즈 {a.focus_below:g} 미만에서만)" if a.focus_below < 1 else ""))
    texts, unread, blank = [], [], []  # Counts only. No caption is shown.
    for i in images:
        try:
            texts.append(read_caption(i["caption"]))
            if texts[-1] == "":
                blank.append(i["caption"])
        except ValueError:
            unread.append(i["caption"])
    if unread:
        stop.append(f"비어 있거나 UTF-8이 아닌 캡션 파일 {len(unread)}개. 학습이 시작하자마자 멈춥니다. 예) {unread[0]}")
    if blank:
        warn.append(f"첫 줄이 빈 캡션 파일 {len(blank)}개. 캡션 없이 학습됩니다. 예) {blank[0]}")
    if a.code_first:
        found = count_codes(texts)
        if found["coded"]:
            warn.append(f"스킨코드가 있는 캡션 {found['coded']}개, 그중 작가 이름 바로 뒤로 옮겨 읽는 캡션 {found['moved']}개. 코드가 없는 {len(images) - found['coded']}개는 그대로입니다. "
                        "캡션 파일은 바뀌지 않습니다")
            if found["artist"] < found["coded"]:
                warn.append(f"스킨코드가 있는 캡션 중 {found['coded'] - found['artist']}개는 첫 단어가 나머지와 다릅니다. 작가 이름이 빠졌거나 맨 앞이 아니면 코드 자리가 달라집니다")
        else:
            stop.append("--code-first: 쉼표 사이에 스킨코드(숫자 6자리, 또는 003393_c)가 있는 캡션이 없습니다")
    if a.schedule_by == "size" and len(arranged(a, images, "size").groups) == 1:
        warn.append("이미지가 한 묶음입니다. 스킨마다 나누려면 폴더를 나누거나 --schedule-group으로 파일 이름의 스킨 부분을 지정하세요")
    room = defaultdict(float)
    room[images[0]["path"].parent] += cache
    room[runs] += saves
    if os.stat(images[0]["path"].parent).st_dev == os.stat(runs).st_dev:
        room = {runs: cache + saves}
    for folder, size in room.items():
        free = shutil.disk_usage(folder).free
        if free < size * 1.05:
            stop.append(f"디스크가 부족합니다: {folder}에 약 {size / 1e9:.0f}GB 필요, {free / 1e9:.0f}GB 남음")
    return stop, warn, images


def sample(images, top, folder, count=4, masks=None, coded=False):
    """Copy a few images that reach the largest resolution, over the range of aspect ratios, with one --focus mask.
    coded: also one caption that --code-first changes."""
    big = [i for i in images if math.prod(i["size"]) >= top**2]
    if len(big) < count:
        big = sorted(images, key=lambda i: -math.prod(i["size"]))[:count]
    big.sort(key=lambda i: (i["size"][0] / i["size"][1], str(i["path"])))
    count = min(count, len(big))
    chosen = [big[(2 * k + 1) * len(big) // (2 * count)] for k in range(count)]
    masks = {k: v for k, v in (masks or {}).items() if k in {str(i["path"]) for i in images}}
    if masks and not any(str(i["path"]) in masks for i in chosen):
        least = min(range(count), key=lambda k: math.prod(chosen[k]["size"]))  # Keep those that reach the resolution.
        chosen[least] = max((i for i in images if str(i["path"]) in masks), key=lambda i: math.prod(i["size"]))
    if coded and not any(has_code(i["caption"]) for i in chosen):
        free = [k for k in range(count) if str(chosen[k]["path"]) not in masks] or range(count)
        least = min(free, key=lambda k: math.prod(chosen[k]["size"]))
        chosen[least] = next(i for i in sorted(images, key=lambda i: -math.prod(i["size"])) if has_code(i["caption"]))
    copied = {}
    groups = defaultdict(list)
    for i in chosen:
        groups[i["subset"]].append(i)
    # sd-scripts settings that only a dataset, not a subset, may hold.
    block = {k: chosen[0]["settings"][k] for k in (
        "enable_bucket", "bucket_no_upscale", "bucket_reso_steps", "min_bucket_reso", "max_bucket_reso", "resolution")
        if k in chosen[0]["settings"]}
    other = {"batch_size", "image_dir", "num_repeats", "network_multiplier", "skip_image_resolution", "validation_seed",
             "validation_split"}
    lines = ["[[datasets]]", *(f"{k} = {json.dumps(v)}" for k, v in block.items()), "batch_size = 1"]
    for number, group in enumerate(groups.values()):
        home = folder / f"images{number}"
        home.mkdir()
        for i in group:
            for source in filter(Path.is_file, (i["path"], i["caption"])):
                shutil.copyfile(source, home / source.name)
            if str(i["path"]) in masks:
                copied[str(home / i["path"].name)] = masks[str(i["path"])]
        keep = {k: v for k, v in group[0]["settings"].items()
                if k not in block and k not in other}
        lines += ["[[datasets.subsets]]", f"image_dir = {json.dumps(str(home), ensure_ascii=False)}", "num_repeats = 1",
                  *(f"{k} = {json.dumps(v, ensure_ascii=False)}" for k, v in keep.items())]
    (folder / "custom.toml").write_text("\n".join(lines) + "\n")
    if copied:
        (folder / "focus").mkdir()
        (folder / "focus" / "focus.json").write_text(json.dumps({k: str(v.resolve()) for k, v in copied.items()}, ensure_ascii=False))
    return count


class Bench:
    def __init__(self, a, gpu, work, count, largest, mean):
        self.a, self.gpu, self.work, self.count, self.mean = a, gpu, work, count, mean
        self.stamp, self.largest = work.name, largest

    def run(self, name, mode, flags, cached=True):
        """One run.sh process. Returns its folder, or the reason it failed."""
        label = f"{self.stamp}_{name}"
        env = {k: v for k, v in os.environ.items() if k != "MOSS_LIMIT"}
        env.update(MOSS_RUNS=str(self.work), MOSS_CACHED=str(int(cached)), MOSS_STATS="1", MOSS_PYTHON=sys.executable)
        if not cached:
            env["MOSS_PREFETCH"] = "0"  # Time each part alone. prepare() works out how they overlap.
        if self.a.leave_vram is not None and mode != "stock" and "--big-vram" not in flags:
            env.update(share(self.a, self.gpu["vram"], audit=True))  # The caps the training run will have.
        elif "--big-vram" not in flags:
            env["MOSS_LIMIT"] = str(self.gpu["vram"] - 2048)  # Audits otherwise stop at 13,600 MiB.
        print(f"[{datetime.now():%H:%M}] {name}", flush=True)
        done = subprocess.run(["bash", str(ROOT / "run.sh"), str(self.a.gpu), "custom", mode, "18", label,
                               *choices(self.a), *flags], env=env, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        if done.returncode:
            return None, done.stdout.strip()[-600:] or f"exit {done.returncode}"
        return self.work / label, None

    def audit(self, name, mode, flags, size):
        epochs = 1 + math.ceil(4 / self.count)
        folder, error = self.run(f"{name}_{size}", mode, [
            *flags, "--schedule", str(size), "--epochs", str(epochs),
            "--audit", str(epochs * self.count), "--audit-warmup", str(self.count)])
        if error:
            return dict(error=error)
        report = json.loads((folder / "audit.json").read_text())
        last = report["steps"][-1]
        # Latents are 1/8 of the image. Buckets trim a little, and small images are never enlarged.
        trained = max(64 * math.prod(s["shape"]) for s in report["steps"])
        if trained < 0.9 * min(size**2, self.largest):
            return dict(error=f"{size}²가 아니라 {math.isqrt(trained)}² 면적으로 학습했습니다")
        return dict(seconds=report["mean"], peak=last["reserved_MiB"],
                    recompute=mode == "boost" and last.get("transfer", {}).get("local", 0) is None,
                    state=[[s.get(k) for k in ("output", "weights", "gradients", "adam")] for s in report["steps"]])

    def prepare(self, size):
        """Fill the caches one image at a time. Return the seconds per image of a run that prefetches."""
        folder, error = self.run(f"prepare_{size}", "boost", [*self.profile, "--schedule", str(size), "--audit", "1"], cached=False)
        times = sorted(f.stat().st_mtime for f in self.work.glob("images*/*_mosstile*.npz"))
        gaps = sorted(b - a for a, b in zip(times, times[1:]))
        if error or not gaps:
            return error, None
        return None, self.overlapped(gaps[len(gaps) // 2], ROOT / "logs" / f"{self.stamp}_prepare_{size}.log")

    def overlapped(self, both, log):
        """Whichever is slower, the VAE or the workers. Allow 1.5 times for workers that share memory and cores."""
        found = re.findall(r"Opened (\d+) here in ([\d.]+) s", log.read_text() if log.is_file() else "")
        workers, _ = prefetch.plan(self.mean)
        if not found or workers < 1:
            return both
        opening = float(found[-1][1]) / int(found[-1][0])
        return min(both, max(both - opening, 1.5 * opening / workers))

    def candidates(self):
        self.profile = ["--blackwell" if self.gpu["sm"] == [12, 0] else "--ada-1k"]
        out = [("stock", "stock", [], False), ("boost", "boost", self.profile, False)]
        if self.gpu["vram"] >= 40 << 10:
            big = [*self.profile, "--big-vram"]
            out.append(("bigvram", "boost", big, False))  # With --leave-vram only measured, for comparison.
            if self.a.leave_vram is None:
                self.profile = big
        if self.gpu["sm"] == [12, 0]:
            out += [(name, "boost", [*self.profile, "--gb206", mode], True)
                    for name, mode in (("fp8pack", "linear8-pack"), ("fp8dense", "linear8-dense"))]
        return out

    def smoke(self, mode, flags):
        """Train and save for real, resume from the middle, and compare the two LoRAs. The same for a stop of short epochs."""
        plan = ",".join(f"{size}:1" for size, _ in self.a.entries)
        flags = [*flags, "--schedule", plan, "--schedule-by", self.a.schedule_by, "--schedule-rounds", str(self.a.schedule_rounds),
                 "--epochs", "2", *noise(self.a)]
        if fall := min(self.a.lr_fall_rounds, 2 * self.a.schedule_rounds - 1):
            flags += ["--lr-fall-rounds", str(fall)]
        if (self.work / "focus").is_dir():
            flags += ["--focus", str(self.work / "focus"), *focus(self.a)]
        every, total = max(1, self.count // 2), 2 * self.count
        folder, error = self.run("save", mode, [*flags, "--save-every-steps", str(every)])
        if error:
            return dict(error=error)
        states = {int(f.name[14:22]): f for f in folder.glob("moss_lora-step????????-state")}
        state = states[max(s for s in states if s < total)]
        again, error = self.run("resume", mode, [*flags, "--resume", str(state)])
        same = None if error else tensors(folder / "moss_lora.safetensors") == tensors(again / "moss_lora.safetensors")
        out, made = dict(resume_error=error, resume_same=same), [folder]
        if self.a.stop_every_rounds:
            # Stop where the first short epoch ends, then continue from the state it names in a new run.
            every = min(self.a.stop_every_rounds, 2 * self.a.schedule_rounds - 1)  # This test trains 2 epochs.
            part, error = self.run("stop", mode, [*flags, "--stop-every-rounds", str(every)])
            made.append(part)
            if not error and not (part / "stopped.json").is_file():
                error = "멈추지 않고 끝까지 학습했습니다"
            if not error:
                rest, error = self.run("continue", mode, [*flags, "--resume", json.loads((part / "stopped.json").read_text())["state"]])
            out |= dict(stop_error=error, stop_same=None if error else
                        tensors(folder / "moss_lora.safetensors") == tensors(rest / "moss_lora.safetensors"))
        for f in [g for x in made if x for g in x.glob("moss_lora-step????????-state")]:
            shutil.rmtree(f)  # Large, and only made for this test.
        return out


def tensors(path):
    """Contents of a safetensors file without its metadata."""
    raw = path.read_bytes()
    size = int.from_bytes(raw[:8], "little")
    header = json.loads(raw[8:8 + size])
    header.pop("__metadata__", None)
    return {k: (v["dtype"], v["shape"], raw[8 + size + v["data_offsets"][0]:8 + size + v["data_offsets"][1]])
            for k, v in header.items()}


def choose(candidates, results, steps, allow_lossy, compare=()):
    """Fastest exact option, and the fastest lossy one. Hours are per epoch. Options in `compare` are only measured."""
    hours, rejected, unverified = {}, {}, []
    for name, _, _, lossy in candidates:
        rows = results[name]
        failed = next((f"{size}: {r['error']}" for size, r in rows.items() if "error" in r), None)
        if failed:
            rejected[name] = failed
            continue
        if not lossy and name != "stock":
            known = [size for size in rows if "error" not in results["stock"][size]]
            if any(rows[size]["state"] != results["stock"][size]["state"] for size in known):
                rejected[name] = "순정과 학습 결과가 다릅니다"
                continue
            if len(known) < len(rows):
                unverified.append(name)
        hours[name] = sum(steps[size] * r["seconds"] for size, r in rows.items()) / 3600
    exact = [n for n, *_, lossy in candidates if n in hours and not lossy and n not in compare]
    fast = [n for n, *_, lossy in candidates if n in hours and lossy and n not in compare]
    best = min(exact, key=hours.get, default=None)
    quick = min(fast, key=hours.get, default=None)
    gain = 1 - hours[quick] / hours[best] if best and quick else None
    pick = quick if allow_lossy and gain is not None and gain >= LOSSY_GAIN else best
    return dict(pick=pick, exact=best, lossy=quick, lossy_gain=gain, hours=hours, rejected=rejected, unverified=unverified,
                compare=list(compare))


def share(a, vram, audit=False):
    """Environment of a trainer without --big-vram that leaves a.leave_vram GiB of the card to other work. The activations
    that no longer fit in VRAM go to pinned system RAM, so the cap for them is --big-vram's (rs_moss.ada.roomy.host_budget)
    plus the same amount. With 0 nothing is left, and the trainer still keeps its activations instead of recomputing."""
    from rs_moss.ada.roomy import host_budget
    leave = a.leave_vram or 0
    env = dict(MOSS_LIMIT=str(vram - 1024 * leave)) if leave else dict(MOSS_LIMIT=str(vram - 2048)) if audit else {}
    env["MOSS_RAM"] = str(host_budget(a.rank) + 1024 * leave)  # Audits without a limit stop at 13,600 MiB.
    return env


def training(a, runs, mode, flags, seconds):
    every = a.save_every_steps or max(100, round(3600 / seconds / 100) * 100)  # About once an hour.
    need = run_disk(a, every)
    args = [*flags, "--schedule", a.schedule, *order(a), *choices(a), "--epochs", str(a.epochs), *noise(a),
            "--save-every-steps", str(every), "--save-state"]
    head = (f"#!/bin/bash\nset -eu\ncd {shlex.quote(str(ROOT))}\n"
            "unset ${!MOSS_LAZY_@}\n"  # Ruins training. See LAZY.md.
            f"export MOSS_RUNS={shlex.quote(str(runs))} MOSS_CACHED=0 MOSS_STATS=1 MOSS_PYTHON={shlex.quote(sys.executable)}\n"
            + "".join(f"export {k}={shlex.quote(os.environ[k])}\n" for k in ("MOSS_MODELS", "MOSS_TOKENIZER") if k in os.environ)
            + ("".join(f"export {k}={v}\n" for k, v in share(a, a.vram).items())
               if a.leave_vram is not None and mode != "stock" and "--big-vram" not in flags else ""))
    if not a.stop_every_rounds:
        return head + f"exec bash run.sh {a.gpu} custom {mode} 18 {a.name} {shlex.join(args)}\n"
    # Short epochs: every call trains up to the next stop and ends. Calling it again continues from the state saved there.
    return head + ("# 짧은 에포크: 실행할 때마다 다음 멈춤까지 학습하고 끝납니다. 다시 실행하면 저장된 상태에서 이어집니다.\n"
                   "# run.sh의 잠금(logs/run.lock)을 다음 실행을 고르기 전에 잡고, run.sh에 그대로 넘깁니다(9번).\n"
                   "mkdir -p logs\nexec 9>>logs/run.lock\nflock -n 9 || { echo '학습이 이미 돌고 있습니다' >&2; exit 2; }\n"
                   "# 마지막 숫자: 이 파일을 쓸 때의 학습 코드. 코드가 바뀌었으면 시작하지 않습니다(STYLE_3K.md).\n"
                   f'next=$("$MOSS_PYTHON" -Bm rs_moss.segments "$MOSS_RUNS" {a.name} "$PWD/logs" {need:.0f} {a.code})\n'
                   'eval "set -- $next"\n'
                   f'exec bash run.sh {a.gpu} custom {mode} 18 "$1" {shlex.join([*args, "--stop-every-rounds", str(a.stop_every_rounds)])} "${{@:2}}"\n')


def defaults(a):
    return dict(schedule_by=a.schedule_by, schedule_rounds=a.schedule_rounds, lr_fall_rounds=a.lr_fall_rounds, focus=a.focus or "없음", code_first="켬" if a.code_first else "끔", rank=a.rank, alpha=a.alpha or a.rank, lr=a.lr, epochs=a.epochs, noise_levels=a.noise_levels,
                even_noise="켬" if a.even_noise else "끔",
                background=a.background or "없음", seed=a.seed)


def run_disk(a, every):
    """Disk one short epoch writes: up to three states at once (two hourly ones and its stop) and a LoRA at every save,
    and the epoch-end save of sd-scripts if the short epoch spans the end of an epoch."""
    extra = getattr(a, "crossing", 0)
    return a.rank / 512 * ((3 + extra) * STATE_BYTES + (getattr(a, "longest", 0) / every + 2 + extra) * LORA_BYTES)


def said(value):
    return "켬" if value is True else "끔" if value is False else "없음" if value is None else str(value)


def show(values):
    return ", ".join(f"`{k.replace('_', '-')} {v}`" for k, v in values.items()) or "없음"


def describe(a, gpu, warn, rows, candidates, results, caching, picked, smoke, script):
    lines = ["# 서버 테스트 결과", "", f"- GPU: {gpu['name']}, SM {gpu['sms']}개, VRAM {gpu['vram']} MiB, 전력 제한 {gpu['power.limit']}W",
             f"- 고정한 값: {show(a.fixed)}",
             f"- 정하지 않아 기본값을 쓴 것: {show({k: v for k, v in defaults(a).items() if k not in a.fixed})}",
             f"- 에포크당 {round(sum(r['steps'] for r in rows))}스텝", ""]
    lines += [f"- ⚠ {w}" for w in warn] + [""] * bool(warn)
    sizes = [r["size"] for r in rows]
    lines += ["| 설정 | " + " | ".join(f"{s}² 초/스텝" for s in sizes) + " | 1에포크 | VRAM 피크 | 결과 |", "|---" * (len(sizes) + 4) + "|"]
    for name, _, flags, lossy in candidates:
        r = results[name]
        cells = ["실패" if "error" in r[s] else f"{r[s]['seconds']:.2f}" + " (재계산)" * r[s]["recompute"] for s in sizes]
        peak = max((r[s]["peak"] for s in sizes if "error" not in r[s]), default=None)
        state = ("손실 있음" if lossy else "기준" if name == "stock" else "대조 못 함" if name in picked["unverified"] else "순정과 같음")
        if name in picked["rejected"]:
            state = "제외"
        elif name in picked.get("compare", ()):
            state = "기준 (학습에는 쓰지 않음)" if name == "stock" else "비교용 (쓰지 않음)"
        hours = f"{picked['hours'][name]:.1f}시간" if name in picked["hours"] else "-"
        lines.append(f"| {'**선택** ' * (name == picked['pick'])}`{' '.join(flags) or 'stock'}` | " + " | ".join(cells)
                     + f" | {hours} | {f'{peak / 1024:.0f} GiB' if peak else '-'} | {state} |")
    lines += ["", *(f"- 제외 `{n}`: {' '.join(why.split())[-300:]}" for n, why in picked["rejected"].items())]
    if a.leave_vram is not None:
        env = share(a, gpu["vram"])
        if a.leave_vram:
            lines.append(f"- 연구용으로 VRAM {a.leave_vram} GiB를 남깁니다. 학습기 VRAM 상한 {int(env['MOSS_LIMIT']):,} MiB, "
                         f"VRAM에 못 들어가는 중간값을 둘 RAM 상한 {int(env['MOSS_RAM']):,} MiB. 순정과 `--big-vram`은 비교용이라 이 상한 없이 쟀고, "
                         f"나머지는 이 상한으로 쟀습니다. 함께 돌리는 연구 프로그램은 `python -m rs_moss.alongside --vram {a.leave_vram - 2} "
                         f"--ram {RESEARCH_RAM >> 10} -- <명령>`으로 돌리세요(VRAM {a.leave_vram - 2} GiB, RAM {RESEARCH_RAM >> 10} GiB를 넘으면 그 프로그램만 멈춤, STYLE_3K.md). "
                         "GPU를 나눠 쓰는 동안은 학습이 더 느려집니다.")
        else:
            lines.append(f"- `--leave-vram 0`: 연구용 VRAM은 남기지 않고 `--big-vram`도 쓰지 않습니다. 중간값을 둘 RAM 상한 {int(env['MOSS_RAM']):,} MiB.")
        big, pick = picked["hours"].get("bigvram"), picked["hours"].get(picked["pick"]) if picked["pick"] else None
        if big and pick:
            lines.append(f"- `--big-vram`(연구용 자리 없음)과 비교: 1에포크 {big:.1f}시간 → {pick:.1f}시간 ({pick / big - 1:+.0%})")
    if picked["lossy_gain"] is not None:
        lines.append(f"- 8비트 행렬곱은 무손실 최선보다 {picked['lossy_gain']:+.0%} 단축. 결과가 달라지므로 "
                     + ("--allow-lossy로 허용했습니다." if a.allow_lossy else "선택하지 않았습니다. 쓰려면 --allow-lossy."))
    if smoke:
        if smoke.get("error"):
            lines.append(f"- ✗ 저장 시험 실패: {' '.join(smoke['error'].split())[-300:]}")
        else:
            lines.append("- 저장 시험 통과. 중단 후 재개: " + (
                f"실패 {' '.join(smoke['resume_error'].split())[-300:]}" if smoke["resume_error"] else
                "이어서 학습한 LoRA가 한 번에 학습한 것과 같음" if smoke["resume_same"] else "동작하지만 결과가 조금 다름"))
        if "stop_same" in smoke:
            lines.append("- 짧은 에포크 시험: " + (
                f"✗ 실패 {' '.join(smoke['stop_error'].split())[-300:]}" if smoke["stop_error"] else
                "멈춘 뒤 이어서 학습한 LoRA가 한 번에 학습한 것과 같음" if smoke["stop_same"] else "✗ 멈춘 뒤 이어서 학습한 결과가 다름"))
        if failed := smoke_failed(a, smoke):
            lines.append(f"- ✗ {failed}. train.sh를 만들지 않았습니다. 이유를 사용자에게 알리고 정하게 하세요")
    if script:
        train = picked["hours"][picked["pick"]] * a.epochs
        cache = sum(r["cached"] * caching[r["size"]] for r in rows) / 3600 if all(caching.values()) else None
        lines += ["", f"- **학습 {train:.1f}시간" + (f" + 처음 한 번 캐시 생성 약 {cache:.1f}시간**" if cache is not None else "** (캐시 생성 시간은 재지 못함)"),
                  "- 샘플보다 작은 이미지는 더 빠르므로 학습 시간은 대체로 상한입니다. 캐시 시간은 글 캐시를 뺀 값이고, 이미지를 여러 장 동시에 여는 것을 계산에 넣은 추정치입니다.",
                  f"- 실행: `bash {script}`"]
        if a.stop_every_rounds:
            stops = getattr(a, "stops", [])
            cache_bytes, save_bytes = getattr(a, "disk", (0, 0))
            lines += [f"- 짧은 에포크 {len(stops) + 1}번 (`--stop-every-rounds {a.stop_every_rounds}`): 한 번에 약 {train / (len(stops) + 1):.1f}시간 "
                      "+ 다시 시작할 때마다 모델을 불러오는 시간. 멈추는 스텝: " + ", ".join(f"{s:,}" for s, _ in stops),
                      f"- 멈출 때마다 그 스텝의 LoRA와 재개 상태를 남기고 끝납니다(상태 하나가 랭크 512에서 약 14GB, {len(stops)}번이면 약 {len(stops) * 14 * a.rank / 512:.0f}GB). "
                      f"같은 `{script}`를 다시 실행하면 거기서 이어집니다. 학습 결과는 한 번에 학습한 것과 같습니다.",
                      f"- 디스크: 캐시 약 {cache_bytes / 1e9:.0f}GB + 저장 약 {save_bytes / 1e9:.0f}GB(한 시간마다의 LoRA와 상태, 모든 멈춤 상태). "
                      "오래된 멈춤 상태(`moss_lora-step…-state`)는 사용자에게 확인한 뒤 지울 수 있습니다.",
                      f"- 학습이 끝날 때까지 `{script}`, `{run_record(a)}`, `{segments.chain(run_record(a).parent, a.name)}`, 실행 폴더, "
                      "그 안의 stopped.json·stop_at.json·finished.json, 로그는 지우지 마세요. `tune*` 폴더는 보고 뒤 지워도 됩니다.",
                      "- 짧은 에포크가 도는 동안의 연구는 이 폴더가 아니라 따로 만든 git worktree에서 합니다. 학습 코드가 바뀌면 "
                      "train.sh가 시작하지 않습니다(`--continue`가 CPU 재개 시험을 돌린 뒤 다시 씀, STYLE_3K.md)."]
    return "\n".join(lines) + "\n"


def main(argv=None):
    runs = Path(os.environ.get("MOSS_RUNS", ROOT / "runs")).resolve()
    models = Path(os.environ.get("MOSS_MODELS", ROOT / "models"))
    runs.mkdir(parents=True, exist_ok=True)
    a = options(argv, runs)
    if a.continue_run and (record := began(a)) is None:
        return 2
    gpu = device(a.gpu)
    a.vram = gpu["vram"]
    stop, warn, images = check(a, gpu, models, runs)
    print(f"{gpu['name']} · SM {gpu['sms']} · {gpu['vram']} MiB · {gpu['power.limit']}W · driver {gpu['driver_version']} · 이미지 {len(images)}장")
    for text in warn:
        print("⚠", text)
    for text in stop:
        print("✗", text)
    if images and not stop:
        print("\n".join(compare_orders(a, images)))
    if stop:
        return 2
    if a.check:
        print("점검 통과")
        return 0
    if a.continue_run:
        return continuation(a, runs, images, record)

    rows, *a.disk = needs(a, images)
    a.stops, a.longest, a.crossing = short_epochs(a, images), longest(a, images), crossing(a, images)
    a.code = segments.code_digest(ROOT)
    for old in (runs / f"{a.name}.train.sh", run_record(a)):  # Of an earlier test whose run never began: a failed test
        if old.is_file():                                       # must leave nothing that could start
            old.unlink()
            print(f"이전 테스트가 만든 {old}을 지웠습니다(이 이름으로 시작한 학습은 없음). 이번 테스트가 통과하면 다시 씁니다")
    work = fresh(runs)
    count = sample(images, max(size for size, _ in a.entries), work, masks=read_masks(a.focus) if a.focus else None, coded=a.code_first)
    areas = [math.prod(i["size"]) for i in images]
    bench = Bench(a, gpu, work, count, max(areas), sum(areas) / len(areas))
    candidates = bench.candidates()
    caching, results = {}, {name: {} for name, *_ in candidates}
    for size, _ in a.entries:
        error, caching[size] = bench.prepare(size)
        if error:
            print(f"✗ {size}² 준비 실패. 고정한 값은 바꾸지 않았습니다. 이유를 사용자에게 알리고 정하게 하세요\n{error}")
            return 1
        for name, mode, flags, _ in candidates:
            results[name][size] = bench.audit(name, mode, flags, size)
            print("   ", results[name][size].get("error", f"{results[name][size].get('seconds', 0):.2f} s"), flush=True)
    steps = {r["size"]: r["steps"] for r in rows}
    # With --leave-vram, the stock trainer and --big-vram run without its caps, so they are only compared.
    picked = choose(candidates, results, steps, a.allow_lossy, compare={"bigvram", "stock"} if a.leave_vram is not None else ())
    smoke = script = None
    if picked["pick"]:
        _, mode, flags, _ = next(c for c in candidates if c[0] == picked["pick"])
        smoke = bench.smoke(mode, flags)
        if not smoke_failed(a, smoke):
            # Short epochs call train.sh again and again, so it lives where deleting test folders cannot take it.
            script = runs / f"{a.name}.train.sh" if a.stop_every_rounds else work / "train.sh"
            seconds = picked["hours"][picked["pick"]] * 3600 / sum(steps.values())
            script.write_text(training(a, runs, mode, flags, seconds))
            if a.stop_every_rounds:  # --continue writes train.sh again from this.
                cache_hours = sum(r["cached"] * (caching[r["size"]] or 0) for r in rows) / 3600
                run_record(a).write_text(json.dumps(dict(
                    name=a.name, test=str(work), frozen=frozen(a), values=tested(a), identity=identity(a), code=a.code,
                    leave_vram=a.leave_vram, options=speeds(candidates, picked, steps), cache_hours=cache_hours,
                    chosen="lossy" if picked["pick"] == picked["lossy"] else "exact"), indent=1, ensure_ascii=False) + "\n")
    text = describe(a, gpu, warn, rows, candidates, results, caching, picked, smoke, script)
    (work / "report.md").write_text(text)
    for row in results.values():
        for r in row.values():
            r.pop("state", None)
    (work / "report.json").write_text(json.dumps(dict(gpu=gpu, warnings=warn, plan=rows, stops=a.stops, results=results, cache_seconds=caching,
                                                      picked=picked, smoke=smoke), indent=1, ensure_ascii=False))
    print("\n" + text + f"\n{work / 'report.md'}")
    if script is None:
        failed = smoke and smoke_failed(a, smoke)
        print(f"✗ {failed or '쓸 수 있는 설정이 없습니다'}. train.sh를 만들지 않았습니다. 고정한 값은 바꾸지 않았습니다. "
              "위의 실패 이유를 사용자에게 알리고 정하게 하세요")
        return 1
    if a.go:
        cache = sum(r["cached"] * (caching[r["size"]] or 0) for r in rows) / 3600
        hours = picked["hours"][picked["pick"]] * a.epochs / (len(a.stops) + 1) + cache  # train.sh trains up to the first stop
        if hours > a.max_hours:
            print(f"시작하지 않음: {'첫 짧은 에포크와 캐시 생성' if a.stops else '학습과 캐시 생성'} 예상 {hours:.1f}시간이 "
                  f"--max-hours {a.max_hours:g}를 넘습니다")
            return 3
        start(a, work, script)
    return 0


def smoke_failed(a, smoke):
    """Why no train.sh may be written, or None."""
    if smoke.get("error"):
        return "저장 시험이 실패했습니다"
    if a.stop_every_rounds:  # Every short epoch after the first continues from a state: it must give one run's LoRA.
        if smoke.get("resume_error") or smoke.get("resume_same") is not True:
            return "중단 후 재개 시험이 실패했거나 결과가 달랐습니다"
        if smoke.get("stop_error") or smoke.get("stop_same") is not True:
            return "짧은 에포크 시험이 실패했거나 멈춘 뒤 이어서 학습한 결과가 달랐습니다"
    return None


def run_record(a):
    """What --continue needs of the test that started a run of short epochs."""
    return a.fixed_path.parent / f"{a.name}.run.json"


def speeds(candidates, picked, steps):
    """The exact and the 8-bit option the test found, for --continue."""
    out = {}
    for key in ("exact", "lossy"):
        if name := picked[key]:
            _, mode, flags, _ = next(c for c in candidates if c[0] == name)
            out[key] = dict(name=name, mode=mode, flags=flags, hours=picked["hours"][name],
                            seconds=picked["hours"][name] * 3600 / sum(steps.values()))
    if "lossy" in out:
        out["lossy"]["gain"] = picked["lossy_gain"]
    return out


def fresh(runs):
    """A new folder for this call. Names sort by time."""
    stamp = f"tune{datetime.now():%Y%m%d%H%M%S}"
    for k in range(1, 100):
        work = runs / (stamp if k == 1 else f"{stamp}_{k}")
        try:
            work.mkdir()
            return work
        except FileExistsError:
            continue
    raise RuntimeError(f"{runs / stamp}: too many folders")


def start(a, work, script):
    with (work / "train.out").open("w") as out:
        process = subprocess.Popen(["bash", str(script)], stdout=out, stderr=subprocess.STDOUT,
                                   stdin=subprocess.DEVNULL, start_new_session=True)
    print(f"학습 시작 (PID {process.pid}). 진행: tail -f {ROOT / 'logs'}/{a.name}*.log")


def code_checks():
    """(passed, the end of the output of the first that failed): CHECKS, as they are in this checkout."""
    for command in CHECKS:
        done = subprocess.run([sys.executable, "-B", *command], cwd=ROOT, capture_output=True, text=True)
        if done.returncode:
            return False, f"{' '.join(command)}:\n{(done.stdout + done.stderr)[-2000:]}"
    return True, ""


def began(a):
    """--continue: the record of the run's test, if the values given now may go on from it. Said before the long checks."""
    path = run_record(a)
    try:
        record = json.loads(path.read_text())
        start, _ = record["frozen"], record["options"]["exact"]  # Both were written by the test
    except (OSError, ValueError, KeyError, TypeError) as exc:
        print(f"✗ {path}를 읽지 못했습니다({exc!r}). --continue는 tune.py가 시작한 짧은 에포크 학습에만 씁니다. 이 파일을 지우지 마세요")
        return None
    default, changed = {x.dest: x.default for x in parser()._actions}, []
    try:
        now = identity(a)
    except (OSError, ValueError) as exc:
        print(f"✗ --schedule-group이나 --focus를 읽지 못했습니다: {exc!r}. 아무것도 바꾸지 않았습니다")
        return None
    known = record.get("identity") or {}
    for key, value in frozen(a).items():  # What the trainer refuses on resume, and what would no longer be the tested run
        old = start.get(key, default.get(key))
        if key in ("schedule_group", "focus") and known:  # train.py knows them by their contents, not their paths
            if known.get(key) != now[key]:
                changed.append(f"--{key.replace('_', '-')} {said(old)} → {said(value)}"
                               + (" (내용이 바뀜)" if alike(key, old, value) else ""))
        elif not alike(key, old, value):
            changed.append(f"--{key.replace('_', '-')} {said(old)} → {said(value)}")
    if changed:
        print("✗ 짧은 에포크 학습을 시작한 뒤에는 바꿀 수 없는 값입니다: " + ", ".join(changed) + ". 시작할 때의 값으로 주세요. "
              "이 값을 바꾸려면 새 --name으로 처음부터 학습해야 합니다(사용자가 정함). 아무것도 바꾸지 않았습니다")
        return None
    if (record.get("leave_vram") is None) != (a.leave_vram is None):
        print("✗ --leave-vram을 켜고 끄는 것은 시험에서 정합니다(고를 수 있는 속도 설정이 달라짐). 시작할 때처럼 주세요. 아무것도 바꾸지 않았습니다")
        return None
    return record


def continuation(a, runs, images, record):
    """--continue: train.sh again for the rest of a run of short epochs, with the speed option of its test."""
    path, options = run_record(a), record["options"]
    key, note = "exact", []
    if a.allow_lossy:
        lossy = options.get("lossy")
        if lossy and lossy["gain"] is not None and lossy["gain"] >= LOSSY_GAIN:
            key = "lossy"
            note.append(f"- `--allow-lossy`: 시험에서 잰 8비트 설정(`{' '.join(lossy['flags'])}`, {lossy['gain']:+.0%} 단축)으로 바꿉니다. 학습 결과가 달라집니다")
        else:
            note.append(f"- `--allow-lossy`: 시험에서 8비트 설정이 {LOSSY_GAIN:.0%} 넘게 빠르지 않았거나 재지 못해, 무손실 설정을 그대로 씁니다")
    chosen = options[key]
    if a.leave_vram != record.get("leave_vram"):
        note.append(f"- 연구용 VRAM: 시험한 {record.get('leave_vram')} GiB 대신 {a.leave_vram} GiB. 학습 결과는 같고, 이 상한에서의 속도는 재지 않았습니다. "
                    "처음 한 시간의 `stream.jsonl`에서 `local`이 숫자인지(재계산 없음) 확인하세요")
    label, state, _ = segments.following(runs, ROOT / "logs", a.name)
    stops, a.longest, a.crossing = short_epochs(a, images), longest(a, images), crossing(a, images)
    left = [s for s, _ in stops if s > (int(state.name[14:22]) if state else 0)]
    hours = chosen["hours"] * a.epochs / (len(stops) + 1)
    if state is None:  # Cut off before its first save: the caches it did not write come first
        hours += record.get("cache_hours", 0) * a.cache_share
    if a.go and hours > a.max_hours:  # Before anything is written
        print(f"시작하지 않음: 짧은 에포크 하나{'와 남은 캐시' if state is None else ''}에 예상 {hours:.1f}시간이 "
              f"--max-hours {a.max_hours:g}를 넘습니다. 아무것도 바꾸지 않았습니다")
        return 3
    a.code = segments.code_digest(ROOT)
    if a.code != record.get("code"):  # Research or an update changed the training code since train.sh was written
        print(f"학습 코드가 train.sh를 쓸 때와 다릅니다({record.get('code')} → {a.code}). CPU 재개 시험을 돌립니다: "
              + ", ".join(" ".join(c) for c in CHECKS), flush=True)
        passed, why = code_checks()
        if not passed:
            print(f"✗ CPU 재개 시험이 실패했습니다. 아무것도 바꾸지 않았습니다. 바뀐 코드를 되돌리거나 고친 뒤 다시 하세요\n{why}")
            return 2
        note.append(f"- 학습 코드가 바뀌었습니다({record.get('code')} → {a.code}). CPU 재개 시험({', '.join(' '.join(c) for c in CHECKS)})을 통과했습니다")
    script = runs / f"{a.name}.train.sh"
    script.write_text(training(a, runs, chosen["mode"], chosen["flags"], chosen["seconds"]))
    record["history"] = [*record.get("history", []), dict(at=label, option=key, flags=chosen["flags"], fixed=a.fixed, code=a.code)]
    record["code"] = a.code
    path.write_text(json.dumps(record, indent=1, ensure_ascii=False) + "\n")
    write_fixed(a)  # Only now: a refused --continue leaves the fixed values as they were.
    work = fresh(runs)
    text = "\n".join(["# 이어서 학습", "",
                      f"- 다음 실행: `{label}`, " + (f"`{state}`에서 이어서 학습" if state else "첫 짧은 에포크를 처음부터 다시 학습(저장된 상태가 없음)"),
                      f"- 속도 설정: `{' '.join(chosen['flags']) or 'stock'}` ({Path(record['test']).name}의 시험)",
                      f"- 고정한 값: {show(a.fixed)}",
                      f"- 정하지 않아 기본값을 쓴 것: {show({k: v for k, v in defaults(a).items() if k not in a.fixed})}",
                      f"- 남은 멈춤: {len(left)}번" + (" (" + ", ".join(f"{s:,}" for s in left) + "스텝)" if left else ""),
                      f"- 짧은 에포크 한 번에 약 {hours:.1f}시간 + 모델을 불러오는 시간",
                      *note,
                      "- 새로 켠 기법은 이 명령이 GPU에서 시험하지 않습니다. 시작한 뒤 첫 한 시간은 로그와 `stream.jsonl`을 지켜보세요(STYLE_3K.md)",
                      f"- 실행: `bash {script}` (짧은 에포크마다 같은 파일)", ""])
    (work / "report.md").write_text(text)
    print(text)
    if a.go:
        start(a, work, script)
    return 0


if __name__ == "__main__":
    sys.exit(main())
