"""Mark skin that shows faint veins, for train.py --focus.

Reads the pictures only, never captions. Writes a new folder with one mask per chosen picture (grey: skin,
white: where veins are), focus.json, scores.tsv for every picture and sheet.jpg to check by eye. Both are
guesses, learned from the areas the user marked in 35 pictures: tight pale clothes can pass for skin.
Look at the sheet first. To drop a picture, delete its line in focus.json. To correct one, repaint its mask.

    python focus.py /training/A --out $MOSS_RUNS/focus
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
import json
import math
import multiprocessing
import os
from pathlib import Path
import re
import sys
import threading

import cv2
import numpy as np
import torch
from PIL import Image, ImageColor, ImageDraw

from check_detail import fit
from rs_moss import skin, veins
from rs_moss.focus import GREY

SMALL = 8  # Masks are stored at 1/8 of the training size.
SIDE = 420


def ready(small, large):
    """In every worker: the networks that find skin and veins."""
    global SKIN, VEINS
    if parent := multiprocessing.parent_process():  # Do not stay on the GPU after the main process was stopped.
        threading.Thread(target=lambda: (parent.join(), os._exit(1)), daemon=True).start()
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    SKIN, VEINS = skin.Skin(small), veins.Veins(large)


def look(job):
    """One picture at its training size: (share of the picture that is skin, that shows veins, mask, view), or the error."""
    path, resolution, colour = job
    Image.MAX_IMAGE_PIXELS = None
    try:
        with Image.open(path) as image:
            image = image.convert("RGBA")
        _, size = fit(image.size, resolution)
        if min(size) < 64:
            raise ValueError(f"너무 작음 ({image.width}x{image.height})")
        alpha = np.asarray(image.getchannel("A").resize(size, Image.BILINEAR))
        flat = Image.new("RGBA", image.size, colour)
        flat.alpha_composite(image)
        del image
        picture = np.asarray(flat.convert("RGB").resize(size, Image.LANCZOS))
        del flat
    except (OSError, SyntaxError, ValueError) as exc:  # Pillow raises SyntaxError for a damaged PNG.
        return str(exc) or repr(exc)
    height, width = picture.shape[:2]
    half = width // 2, height // 2
    small = cv2.resize(picture, half, interpolation=cv2.INTER_AREA)
    marked = cv2.resize(SKIN(picture), half, interpolation=cv2.INTER_LINEAR) > 0
    marked &= cv2.resize(alpha, half, interpolation=cv2.INTER_AREA) > 127
    lined = VEINS(picture, small, marked)
    mask = Image.fromarray(np.where(lined, np.uint8(255), np.uint8(GREY) * marked)).resize(
        (max(1, width // SMALL), max(1, height // SMALL)), Image.BOX)
    shares = float(marked.mean()), float(lined.mean())
    # The whole picture with both areas, the part with the most veins in full size, and the same part with its faint detail made stronger.
    shown = small.astype(np.float32)
    shown[~marked] = shown[~marked] / 4 + 190
    shown[lined] = shown[lined] * .6 + np.float32((24, 88, 24))
    lined = cv2.resize(lined.astype(np.uint8), (width, height), interpolation=cv2.INTER_NEAREST)
    dense = cv2.boxFilter(lined.astype(np.float32), -1, (SIDE, SIDE), normalize=False, borderType=cv2.BORDER_CONSTANT)
    y, x = np.unravel_index(int(dense.argmax()), dense.shape)
    top, left = (int(np.clip(v - SIDE // 2, 0, max(0, n - SIDE))) for v, n in ((y, height), (x, width)))
    whole, view = Image.fromarray(shown.astype(np.uint8)), Image.new("RGB", (3 * SIDE + 12, SIDE), "white")
    whole.thumbnail((SIDE, SIDE))
    view.paste(whole, (0, 0))
    part, on = picture[top:top + SIDE, left:left + SIDE], lined[top:top + SIDE, left:left + SIDE]
    view.paste(Image.fromarray(part), (SIDE + 6, 0))
    ground = cv2.GaussianBlur(part.astype(np.float32), (0, 0), 16)
    strong = np.clip(ground + 6 * (cv2.GaussianBlur(part.astype(np.float32), (0, 0), .8) - ground), 0, 255).astype(np.uint8)
    rim = (on > 0) & (cv2.erode(on, np.ones((3, 3), np.uint8)) == 0)
    view.paste(Image.fromarray(np.where(rim[..., None], np.uint8((0, 70, 255)), strong)), (2 * SIDE + 12, 0))
    return *shares, mask, view


def sheet(rows, views, path):
    """The best, the worst chosen, and the best left out, so that both limits can be judged."""
    page = Image.new("RGB", (2 * (3 * SIDE + 30), (len(rows) + 1) // 2 * (SIDE + 22)), "white")
    pen = ImageDraw.Draw(page)
    for k, row in enumerate(rows):
        x, y = k % 2 * (3 * SIDE + 30), k // 2 * (SIDE + 22)
        with Image.open(views / f"{row['number']:05d}.jpg") as view:
            page.paste(view, (x, y + 16))
        pen.text((x, y + 2), f"{row['number']}  {'O' if row['chosen'] else 'X'}  veins {row['veins']:.1%}  skin {row['skin']:.0%}", fill="black")
    page.save(path, quality=90)


def spread(rows, count):
    """This many of them, evenly over the list."""
    return [rows[(2 * k + 1) * len(rows) // (2 * count)] for k in range(count)] if len(rows) > count else rows


def main(argv=None):
    from rs_moss import prefetch
    from survey import walk
    from tune import SUFFIXES

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("folder", type=Path)
    p.add_argument("--out", type=Path, required=True, help="A new folder, or the one of a stopped run to go on. --least-veins can be changed for a finished one")
    p.add_argument("--only", metavar="RULE", help="Only paths this regular expression matches")
    p.add_argument("--resolution", type=int, default=3072, help="Judge the pictures at this training area (default 3072)")
    p.add_argument("--least-veins", type=float, default=.01, metavar="SHARE", help="Share of the picture that shows veins (default 0.01)")
    p.add_argument("--background", default="white")
    p.add_argument("--workers", type=int)
    p.add_argument("--dinov3", type=Path, nargs=2, metavar=("SMALL", "LARGE"), default=(None, None),
                   help="The weights that find skin and veins, if they cannot be downloaded")
    a = p.parse_args(argv)
    try:
        ImageColor.getrgb(a.background)
    except ValueError as exc:
        p.error(f"--background: {exc}")
    root = Path(os.path.abspath(a.folder.expanduser()))
    root = root.parent.resolve() / root.name  # The same paths as in survey.py.
    if not root.is_dir():
        p.error(f"{root} is not a folder")
    log, setting = a.out / "rows.jsonl", dict(folder=str(root), resolution=a.resolution, background=a.background)
    rows = []
    if a.out.exists():
        saved = [json.loads(line) for line in log.read_text().splitlines() if line.endswith("}")] if log.is_file() else []
        if not saved or saved[0] != setting:
            p.error(f"{a.out} exists already. Choose a new folder")
        rows = saved[1:]
    paths = sorted(f for f in walk(root) if f.suffix.lower() in SUFFIXES and (a.only is None or re.search(a.only, str(f))))
    if not paths:
        p.error("no pictures")
    first = max([r["number"] for r in rows], default=0) + 1
    known, wanted = {r["path"] for r in rows}, set(map(str, paths))
    paths = [f for f in paths if str(f) not in known]
    if known:
        print(f"이미 본 그림 {len(known)}장은 건너뜁니다. focus.json은 새로 쓰므로 손으로 지운 줄은 다시 생깁니다", flush=True)
    Image.MAX_IMAGE_PIXELS = None
    sizes = []
    for f in spread(paths, 200):
        try:
            with Image.open(f) as image:
                sizes.append(math.prod(image.size))
        except OSError:
            pass
    views = a.out / "views"
    views.mkdir(parents=True, exist_ok=True)
    # Written again on every start: a stopped run can leave half a line at the end.
    part = log.with_suffix(".part")
    part.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in [setting, *rows]))
    part.replace(log)
    try:
        finders = (skin.weights(a.dinov3[0]), veins.weights(a.dinov3[1])) if paths else ()
    except (OSError, ValueError) as exc:
        p.error(f"--dinov3: {exc}")
    # Each worker also holds about 100 bytes per training pixel for the filters, and the networks.
    card = torch.cuda.is_available()
    mean = max(sizes, default=0) + (100 * a.resolution ** 2 + (1.5e9 if card else 4e9)) / prefetch.PIXEL
    workers = max(1, a.workers or min(prefetch.plan(mean)[0], int(torch.cuda.mem_get_info()[0] / 5e9) if card else 999))
    broken = []
    jobs = ((str(f), a.resolution, a.background) for f in paths)
    if workers == 1 and paths:
        ready(*finders)
    with (nullcontext() if workers == 1 else ProcessPoolExecutor(workers, multiprocessing.get_context("spawn"), ready, finders)) as pool, open(log, "a") as journal:
        for number, (f, got) in enumerate(zip(paths, (pool.map if pool else map)(look, jobs)), first):
            if isinstance(got, str):
                broken.append((f, got))
                continue
            share, found, mask, view = got
            view.save(views / f"{number:05d}.jpg", quality=90)
            if found:  # Also below --least-veins, which can then be lowered without looking again.
                mask.save(a.out / f"{number:05d}.png")
            rows.append(dict(path=str(f), number=number, skin=share, veins=found))
            journal.write(json.dumps(rows[-1], ensure_ascii=False) + "\n")
            journal.flush()
            if (number - first) % 100 == 99:
                print(f"{number - first + 1}/{len(paths)}", flush=True)
    for f, why in broken[:5]:
        print(f"⚠ 열지 못함 ({len(broken)}장 중): {f}: {why}")
    if not rows:
        return 1
    rows = sorted((r for r in rows if r["path"] in wanted), key=lambda r: -r["veins"])
    for r in rows:
        r["chosen"] = r["veins"] > 0 and r["veins"] >= a.least_veins
    taken, left = [r for r in rows if r["chosen"]], [r for r in rows if not r["chosen"]]
    (a.out / "focus.json").write_text(json.dumps({r["path"]: f"{r['number']:05d}.png" for r in taken}, indent=1, ensure_ascii=False))
    (a.out / "scores.tsv").write_text("number\tchosen\tveins\tskin\tpath\n" + "".join(
        f"{r['number']}\t{'O' if r['chosen'] else 'X'}\t{r['veins']:.4f}\t{r['skin']:.3f}\t{r['path']}\n" for r in rows))
    sheet(spread(taken, 16) + left[:8], views, a.out / "sheet.jpg")
    print(f"이미지 {len(rows)}장 중 {len(taken)}장에 표시했습니다. 표시한 그림에서 피부는 평균 "
          f"{sum(r['skin'] for r in taken) / max(1, len(taken)):.0%}입니다.")
    print(f"핏줄 자리는 표시한 그림에서 평균 {sum(r['veins'] for r in taken) / max(1, len(taken)):.0%}입니다.")
    print(f"눈으로 확인할 그림: {a.out / 'sheet.jpg'} (O 표시함, X 표시 안 함. 왼쪽부터 핏줄 자리(초록), 줄이지 않은 일부, 같은 곳을 진하게 한 것)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
