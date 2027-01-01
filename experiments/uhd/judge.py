"""Draw the same prompts with the base model and every LoRA, and compare the pictures with the real ones in one table.

  character, outfit   the most similar real picture among many skins shows the right one (CCIP, and the tags of the clothes)
  style               how similar to the artist, the mean over all pictures (CSD)
  veins, skin         vein area on the skin (the finder of focus.py), fine grain and soft shading of the skin, in % of the real pictures
  prompt              tags that a prompt of --prompts asked for and that can be seen

Training captions are used through their caches, so no caption file is opened. They show what was learned. New situations
need --prompts, one per line: group<TAB>prompt<TAB>tags that must be visible, separated by commas. With two groups,
mary_01+anna_02, the first is the character and the second the outfit she borrows. Her head alone is compared then.
A second run with the same --out keeps finished pictures, so the LoRA of a later epoch only costs its own.
"""
import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import json
import math
import os
from pathlib import Path
import random
import re
import sys
import time

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import cv2
import numpy as np
import torch
from PIL import Image, ImageColor

from bootstrap import RUNTIME
from check_detail import caption, fit
from rs_moss import skin, veins
from rs_moss.judges import Judges, nearest, skin_detail, unit
from survey import FRAME

Image.MAX_IMAGE_PIXELS = None  # Originals can be 15,000 pixels wide.

DEVICE = "cuda"
WHOLE = "whole "  # survey.py --whole names its groups like this.
COLUMNS = (("character", "캐릭터"), ("outfit", "의상"), ("borrowed", "빌려 입은 의상"), ("extra", "추가 캐릭터"), ("style", "화풍"), ("extra_style", "추가 캐릭터의 화풍"),
           ("veins", "핏줄"), ("stray", "없는 곳의 핏줄"), ("fine", "피부 결"), ("soft", "피부 명암"), ("seen", "프롬프트"))


def character(group):
    """Skins are named character_number."""
    return group if group.startswith(WHOLE) else re.sub(r"_\d+$", "", group)


def scene(path):
    """A file name without its frame number. Names that are only a number have no scene."""
    match = FRAME.match(Path(path).stem)
    return match[1] if match else Path(path).stem


def choose(groups, skins, each, pool, extra, rule, rng, asked=()):
    """(pictures whose captions are drawn, {group: real pictures to compare with}). asked: groups of --prompts.

    Half of the skins have a picture whose path matches rule, such as interaction scenes, and draw it: they show the veins.
    Frames of a drawn scene are almost the drawn picture itself. They are only compared with if the group has nothing else."""
    own = {g: sorted(files) for g, files in groups.items() if not g.startswith(WHOLE) and len(files) > each}
    special = [g for g in sorted(own) if any(rule.search(f) for f in own[g])]
    some = rng.sample(special, min(len(special), (skins + 1) // 2))
    plain = [g for g in sorted(own) if g not in special] or [g for g in sorted(own) if g not in some]
    some += rng.sample(plain, min(len(plain), skins - len(some)))
    drawn = []
    for g in some:
        files = rng.sample(own[g], len(own[g]))
        files.sort(key=lambda f: not rule.search(f))  # A special one first, then any.
        scenes = list(dict.fromkeys(map(scene, files)))
        files = [f for f in files if len(scenes) == 1 or scene(f) != scenes[-1]]  # One scene stays for the comparison.
        drawn += [(g, f) for f in (files[:1] + rng.sample(files[1:], min(each, len(files)) - 1))]
    for name in extra:
        drawn += [(name, f) for f in rng.sample(sorted(groups[name]), min(2 * each, len(groups[name]) - 1))]
    always = list(dict.fromkeys(some + list(extra) + list(asked)))
    others = [g for g in sorted(groups) if g not in always and not g.startswith(WHOLE)]
    rng.shuffle(others)
    people = {character(g) for g in always}
    turn = defaultdict(int)  # The first other outfit of every drawn character, then the second of every one.
    kin = []
    for g in others:
        if character(g) in people:
            kin.append((turn[character(g)], g))
            turn[character(g)] += 1
    kin = [g for _, g in sorted(kin, key=lambda x: x[0])]
    room = max(0, pool - len(always))
    kin = kin[:max(len(turn), 2 * room // 3)]
    others = [g for g in others if character(g) not in people][:max(0, room - len(kin))]
    used = {os.path.realpath(f) for _, f in drawn}  # Repeated pictures are links.
    shown = {(g, scene(f)) for g, f in drawn if scene(f)}
    left = {}
    for g in always + kin + others:
        rest = sorted({os.path.realpath(f): f for f in groups[g] if os.path.realpath(f) not in used}.values())
        left[g] = [f for f in rest if (g, scene(f)) not in shown] or rest
    return drawn, {g: rng.sample(sorted(files), min(5, len(files))) for g, files in left.items() if files}


def read_prompts(path, groups):
    out = []
    for number, line in enumerate(path.read_text().splitlines(), 1):
        if line.strip() and not line.startswith("#"):
            part = [x.strip() for x in line.split("\t")]
            who, *worn = [x.strip() for x in part[0].split("+")] if part[0] not in groups else part[:1]
            if len(part) not in (2, 3) or {who, *worn} - groups.keys() or len(worn) > 1 or not part[1]:
                raise ValueError(f"line {number}: expected group<TAB>prompt<TAB>tags with a group of --group (or a folder of --extra)")
            out.append(dict(group=who, prompt=part[1], **({"worn": worn[0]} if worn else {}), tags=[t.strip().replace(" ", "_") for t in "".join(part[2:]).split(",") if t.strip()]))
    return out


def open_picture(path, resolution, colour):
    """RGB bytes at training size, on the background colour."""
    with Image.open(path) as image:
        image = image.convert("RGBA")
    size = fit(image.size, resolution)[1]
    flat = Image.new("RGBA", image.size, colour)
    flat.alpha_composite(image)
    return np.asarray(flat.convert("RGB").resize(size, Image.LANCZOS))


class Ruler:
    """Everything that is measured on one picture."""

    def __init__(self):
        self.judges, self.skin, self.veins = Judges(), skin.Skin(skin.weights()), veins.Veins(veins.weights())

    def __call__(self, picture, body=True):
        out = self.judges(Image.fromarray(picture))
        if not body:
            return out
        height, width = picture.shape[:2]
        half = cv2.resize(picture, (width // 2, height // 2), interpolation=cv2.INTER_AREA)
        marked = cv2.resize(self.skin(picture), (width // 2, height // 2), interpolation=cv2.INTER_LINEAR) > 0
        out["veins"] = float(self.veins(picture, half, marked).sum() / max(1, marked.sum()))
        out["bare"] = float(marked.mean())
        out["detail"] = skin_detail(half, veins.open_skin(half.astype(np.float32), marked))
        return out


def table(models, real, drawn, pool, clothes, names):
    """Rows of numbers. models: {label: [measured picture, ...]} in the order of drawn: dicts with group, and real or tags."""
    people = defaultdict(list)
    for g, members in pool.items():
        people[character(g)] += members
    heads = {p: [m for m in members if m.get("head") is not None] for p, members in people.items()}
    heads = {p: members for p, members in heads.items() if members}
    index = {n: k for k, n in enumerate(names)}
    rows = []
    for label, pictures in models.items():
        got = defaultdict(list)
        for job, one, twin in zip(drawn, pictures, real):
            g = job["group"]
            if "worn" in job:
                got["borrowed"].append(nearest(one, pool, clothes, body=False) == job["worn"])
            if g.startswith(WHOLE):
                got["extra"].append(nearest(one, people) == g)
            elif "worn" not in job:
                got["character"].append(nearest(one, people) == character(g))
                got["outfit"].append(nearest(one, pool, clothes) == g)
            elif character(g) not in heads:
                got["character"].append(nearest(one, people) == character(g))
            elif one.get("head") is not None:  # Borrowed clothes look like their owner: only the head tells who wears them.
                got["character"].append(nearest(one, heads, key="head") == character(g))
            # The artist without this character, whose own look would count as style.
            artist = [m["style"] for k, members in pool.items() if not k.startswith(WHOLE) and character(k) != character(g) for m in members]
            if artist and not (g.startswith(WHOLE) and twin is not None):  # The captions of the extra character do not ask for the artist.
                got["extra_style" if g.startswith(WHOLE) else "style"].append(float(one["style"] @ unit(np.mean(artist, 0))))
            if twin is not None and not g.startswith(WHOLE):
                if twin["veins"] * twin["bare"] >= .01:  # As focus.py chooses: where the real picture shows veins.
                    got["veins"].append((one["veins"], twin["veins"]))
                else:
                    got["stray"].append(one["veins"])
                if one["detail"] and twin["detail"]:
                    for key, band in (("fine", 0), ("soft", 2)):
                        got[key].append(math.log(one["detail"][band] / twin["detail"][band]))
            known = [t for t in job.get("tags", ()) if t in index]
            if known:
                got["seen"].append(np.mean([one["tags"][index[t]] > .35 for t in known]))
        row = dict(label=label, count={k: len(v) for k, v in got.items()})
        for key, values in got.items():
            row[key] = (float(sum(a for a, _ in values) / sum(b for _, b in values)) if key == "veins"
                        else float(math.exp(np.median(values))) if key in ("fine", "soft") else float(np.mean(values)))
        rows.append(row)
    return rows


def report(rows, pool, prompts=()):
    """Markdown: what the training captions gave, and apart from it what new prompts gave."""
    def grid(rows):
        shown = [(k, name) for k, name in COLUMNS if any(k in r for r in rows)]
        cells = lambda r: ["" if k not in r else (f"{r[k]:.3f}" if "style" in k else f"{r[k]:.1%}" if k == "stray" else f"{r[k]:.0%}")
                           + f" ({r['count'][k]}장)" for k, _ in shown]
        return ["| | " + " | ".join(name for _, name in shown) + " |", "|---" * (len(shown) + 1) + "|",
                *("| " + " | ".join([r["label"], *cells(r)]) + " |" for r in rows)]

    people = len({character(g) for g in pool})
    return "\n".join([
        "## 학습 캡션으로 다시 그리기", "", *grid(rows), *(["", "## 새 프롬프트", "", *grid(prompts)] if prompts else []), "",
        f"찍어서 맞힐 확률은 캐릭터 {1 / people:.0%}, 의상 {1 / len(pool):.0%}입니다. 괄호는 그 값을 낸 그림 수입니다.",
        "'원본'은 같은 캡션의 실제 그림을 같은 방법으로 잰 것이라 이 자가 얼마나 맞는지 보여 줍니다. LoRA가 원본과 비슷하면 잘 배운 것입니다.",
        "핏줄, 피부 결(가는 무늬), 피부 명암(부드러운 음영)은 원본이 100%입니다. 100%를 크게 넘으면 지나치게 그리는 것입니다.",
        "'없는 곳의 핏줄'은 원본에 핏줄이 없는 그림에서 피부에 핏줄이 보이는 넓이입니다. '원본' 줄보다 크게 늘면 아무 데나 그리는 것입니다.",
        "그림 20장이면 맞힌 비율은 우연히 20%p쯤 달라질 수 있습니다."])


def draw(jobs, models, size, steps, guidance, seed, out, folder):
    """Write out/<label>/<number>.png for every job and model that is missing."""
    todo = {label: [k for k in range(len(jobs)) if not (out / label / f"{k:03d}.png").is_file()] for label in models}
    total = sum(map(len, todo.values()))
    if not total:
        return
    if DEVICE == "cuda" and not torch.cuda.is_available():
        raise SystemExit("그림을 만들려면 CUDA GPU가 필요합니다")
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "finetune"))
    sys.path.insert(0, str(RUNTIME / "stock"))
    from library import flux2_vae, moss_image_train_utils, moss_image_utils
    from paired_eval import add_lora
    from safetensors.torch import load_file
    device = torch.device(DEVICE)
    encoder = moss_image_utils.load_text_encoder(str(folder / "text_encoders/qwen3.5_9b_int8_convrot.safetensors"), torch.bfloat16, device)
    tokenizer = moss_image_utils.load_tokenizer(os.getenv("MOSS_TOKENIZER", str(folder / "tokenizer")))
    texts = [""] + [j["prompt"] for j in jobs if "prompt" in j]
    with torch.no_grad():
        text = {t: e.cpu() for t, e in zip(texts, moss_image_utils.encode_tokens(encoder, moss_image_utils.tokenize_prompts(tokenizer, texts), device))}
    del encoder
    torch.cuda.empty_cache()
    vae = flux2_vae.load_flux2_vae(str(folder / "vae/flux2-vae.safetensors"), torch.float32, device).eval()
    dit = moss_image_utils.load_moss_image_model(device, str(folder / "diffusion_models/moss_image_base_bf16.safetensors"), "torch", True,
                                                 device, torch.bfloat16).eval().requires_grad_(False)
    pad = lambda e: moss_image_utils.pad_text_embeds([e.to(device)])
    began, done = time.time(), 0
    for label, path in models.items():
        hooks = add_lora(dit, load_file(path)) if path and todo[label] else []
        (out / label).mkdir(exist_ok=True)
        for k in todo[label]:
            job = jobs[k]
            prompt = text[job["prompt"]] if "prompt" in job else caption(Path(job["real"]).with_name(Path(job["real"]).stem + "_moss_te.npz"))[0]
            width, height = job["size"]
            latent = moss_image_train_utils.generate_latents(dit, *pad(prompt), *pad(text[""]), height, width, steps, guidance, 5.0, (22,),
                                                             seed + k, device, show_progress=False)
            with torch.no_grad():
                x = vae.decode_from_dit(latent.float())
            image = ((x[0].clamp(-1, 1).permute(1, 2, 0).float().cpu().numpy() + 1) * 127.5).round().astype(np.uint8)
            part = out / label / f"{k:03d}.part"
            Image.fromarray(image).save(part, "PNG")
            part.rename(part.with_suffix(".png"))
            done += 1
            if done in (1, 3) or done % 10 == 0:
                each = (time.time() - began) / done
                print(f"{label} {done}/{total}장, 장당 {each:.0f}초, 남은 시간 약 {each * (total - done) / 60:.0f}분", flush=True)
        for h in hooks:
            h.remove()


def sheet(columns, path, height=360):
    """One row per prompt: the real picture, then every model."""
    rows = [[None if x is None else x.resize((max(1, round(x.width * height / x.height)), height), Image.LANCZOS) for x in row] for row in columns]
    wide = [max([x.width for row in rows if (x := row[c]) is not None] or [1]) for c in range(len(rows[0]))]
    page = Image.new("RGB", (sum(wide) + 6 * len(wide), (height + 6) * len(rows)), "white")
    for r, row in enumerate(rows):
        for c, x in enumerate(row):
            if x is not None:
                page.paste(x, (sum(wide[:c]) + 6 * c, r * (height + 6)))
    page.save(path, quality=88)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--group", type=Path, required=True, help="groups.json of survey.py --save-groups, as in training")
    p.add_argument("--lora", nargs="*", default=[], metavar="NAME=FILE", help="LoRAs to compare, such as 1epoch=/runs/a/moss_lora-000001.safetensors")
    p.add_argument("--out", type=Path, required=True, help="Folder for the pictures and the table. The same one again adds LoRAs")
    p.add_argument("--extra", action="append", default=[], metavar="FOLDER", help="A --whole folder that is one more character, such as C")
    p.add_argument("--prompts", type=Path, help="Text file with prompts for new situations")
    p.add_argument("--skins", type=int, default=12, help="Skins to draw (default 12)")
    p.add_argument("--each", type=int, default=2, help="Pictures of each, twice as many of --extra (default 2)")
    p.add_argument("--pool", type=int, default=30, help="Skins to choose from when a picture is recognised (default 30)")
    p.add_argument("--with", dest="rule", default="(?i)dating|상호작용", metavar="REGEX", help="Half of the skins have such a picture and draw it")
    p.add_argument("--size", type=int, default=2560, help="Drawn at the area of SIZE x SIZE at most (default 2560)")
    p.add_argument("--steps", type=int, default=28)
    p.add_argument("--guidance", type=float, default=4.0)
    p.add_argument("--background", default="white", help="As in training (default white)")
    p.add_argument("--models", type=Path, default=os.getenv("MOSS_MODELS"), help="Default: $MOSS_MODELS")
    p.add_argument("--seed", type=int, default=1234)
    a = p.parse_args(argv)
    models = {"순정": None}
    for item in a.lora:
        name, _, file = item.partition("=")
        if not file or not Path(file).is_file() or not re.fullmatch(r"[\w.-]+", name) or name in (*models, "원본"):
            p.error(f"--lora {item}: expected a new name, = and a file")
        models[name] = Path(file)
    if min(a.skins, a.each, a.steps) < 1 or a.size < 512 or not a.models:
        p.error("--skins, --each and --steps must be positive, --size at least 512, and --models is needed")
    try:
        rule, colour = re.compile(a.rule), (*ImageColor.getrgb(a.background)[:3], 255)
        groups = defaultdict(list)
        for path, g in json.loads(a.group.read_text()).items():
            if g:
                groups[g].append(path)
        extra = [WHOLE + e for e in a.extra]
        if set(extra) - groups.keys():
            raise ValueError(f"--extra: {', '.join(set(extra) - groups.keys())} is not in {a.group}")
        prompts = read_prompts(a.prompts, {g: f for g, f in groups.items() if not g.startswith(WHOLE) or g in extra}) if a.prompts else []
    except (OSError, ValueError, re.error, AttributeError) as exc:
        p.error(str(exc))
    drawn, pool = choose(groups, a.skins, a.each, a.pool, extra, rule, random.Random(a.seed), sorted({g for j in prompts for g in (j["group"], j.get("worn", j["group"]))}))
    if not drawn:
        p.error("--group: no skin with enough pictures")
    jobs = []
    for g, file in drawn:
        with Image.open(file) as image:
            jobs.append(dict(group=g, real=file, size=list(fit(image.size, a.size)[0])))
    side = [round(a.size * r / 16) * 16 for r in (.828, 1.208)]
    jobs += [dict(j, size=side) for j in prompts]
    lost = [j["real"] for j in jobs if "real" in j and not Path(j["real"]).with_name(Path(j["real"]).stem + "_moss_te.npz").is_file()]
    if lost:
        p.error(f"{len(lost)} pictures have no caption cache, such as {lost[0]}. Use the --group of the training folder")
    plan = json.loads(json.dumps(dict(jobs=jobs, pool=pool, steps=a.steps, guidance=a.guidance, seed=a.seed, background=a.background)))
    saved = a.out / "plan.json"
    if saved.is_file() and json.loads(saved.read_text()) != plan:
        p.error(f"{a.out} holds pictures of other settings. Give a new --out")
    for name, file in models.items():
        note = a.out / f"{name}.json"
        if file and note.is_file() and json.loads(note.read_text()) != [str(file.resolve()), file.stat().st_size, file.stat().st_mtime]:
            p.error(f"{a.out} holds pictures of another LoRA named {name}. Give it another name")
    a.out.mkdir(parents=True, exist_ok=True)
    saved.write_text(json.dumps(plan, indent=1, ensure_ascii=False))
    for name, file in models.items():
        if file:
            (a.out / f"{name}.json").write_text(json.dumps([str(file.resolve()), file.stat().st_size, file.stat().st_mtime]))
    print(f"스킨 {len({g for g, _ in drawn if not g.startswith(WHOLE)})}개, 프롬프트 {len(jobs)}개 × 모델 {len(models)}개", flush=True)
    draw(jobs, models, a.size, a.steps, a.guidance, a.seed, a.out, a.models)
    torch.cuda.empty_cache()

    print("원본과 생성한 그림을 재는 중", flush=True)
    ruler = Ruler()
    flat = [(g, f) for g, files in pool.items() for f in files]
    with ThreadPoolExecutor(min(8, os.cpu_count() or 1)) as threads:  # Opening is slow, measuring is not. Few at a time: they are large.
        def measured(files, body=True):
            for start in range(0, len(files), 8):
                for picture in threads.map(lambda f: open_picture(f, a.size, colour), files[start:start + 8]):
                    yield ruler(picture, body)
        known = defaultdict(list)
        for (g, _), one in zip(flat, measured([f for _, f in flat], False)):
            known[g].append(one)
        real = list(measured([f for _, f in drawn]))
        results = {name: list(measured([a.out / name / f"{k:03d}.png" for k in range(len(jobs))])) for name in models}
    n = len(drawn)
    rows = table({"원본": real, **{name: got[:n] for name, got in results.items()}}, real, jobs[:n], known, ruler.judges.clothes, ruler.judges.names)
    fresh = table({name: got[n:] for name, got in results.items()}, [None] * len(prompts), jobs[n:], known, ruler.judges.clothes, ruler.judges.names) if prompts else []
    text = report(rows, known, fresh)
    (a.out / "table.md").write_text(text + "\n")
    (a.out / "table.json").write_text(json.dumps(dict(captions=rows, prompts=fresh), indent=1, ensure_ascii=False))
    small = lambda path: Image.fromarray(open_picture(path, 720, colour))
    sheet([[small(j["real"]) if "real" in j else None] + [small(a.out / name / f"{k:03d}.png") for name in models] for k, j in enumerate(jobs)],
          a.out / "sheet.jpg")
    print(f"{text}\n\n나란히 놓은 그림: {a.out / 'sheet.jpg'} (왼쪽부터 원본, {', '.join(models)})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
