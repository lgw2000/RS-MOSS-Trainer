"""Mark skin that shows faint lines such as veins, for train.py --focus.

Reads the pictures only, never captions. Writes a new folder with one grey mask per chosen picture,
focus.json, scores.tsv for every picture and sheet.jpg to check by eye. The rule is a guess from colours:
warm walls, gold and pale clothes can pass for skin. Look at the sheet first. To drop a picture, delete its
line in focus.json. To correct one, repaint its mask.

    python focus.py /training/A --out $MOSS_RUNS/focus
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import math
import multiprocessing
import os
from pathlib import Path
import re
import sys

import cv2
import numpy as np
from PIL import Image, ImageColor, ImageDraw

from check_detail import fit, lines

SMALL = 8  # Masks are stored at 1/8 of the training size.
SIDE = 420


def skin(picture, alpha=None):
    """[H, W] of bools: light, slightly coloured and between pink and orange. Small spots are dropped, small holes filled."""
    x = cv2.GaussianBlur(picture, (0, 0), 3).astype(np.float32)
    top = x.max(-1)
    spread = top - x.min(-1)
    share = spread / np.maximum(top, 1)
    hue = 60 * (x[..., 1] - x[..., 2]) / np.maximum(spread, 1e-3)  # Of colours with red on top.
    found = (x[..., 0] >= top - 1e-3) & (top > 150) & (share > .06) & (share < .5) & (hue > -12) & (hue < 42)
    if alpha is not None:
        found &= alpha > 127
    found = cv2.morphologyEx(found.astype(np.uint8), cv2.MORPH_OPEN, np.ones((9, 9), np.uint8))
    found = cv2.morphologyEx(found, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
    for value, least in ((1, .002), (0, .004)):  # Spots, then holes such as highlights.
        _, label, stats, _ = cv2.connectedComponentsWithStats((found == value).astype(np.uint8), connectivity=4)
        few = stats[:, cv2.CC_STAT_AREA] < least * found.size
        few[0] = False
        found[few[label]] = 1 - value
    return found > 0


def look(job):
    """One picture at its training size: (skin share, lines per 1,000 pixels of skin, mask, view), or the error."""
    path, resolution, colour = job
    Image.MAX_IMAGE_PIXELS = None
    cv2.setNumThreads(1)
    try:
        with Image.open(path) as image:
            image = image.convert("RGBA")
        _, size = fit(image.size, resolution)
        alpha = np.asarray(image.getchannel("A").resize(size, Image.BILINEAR))
        flat = Image.new("RGBA", image.size, colour)
        flat.alpha_composite(image)
        del image
        picture = np.asarray(flat.convert("RGB").resize(size, Image.LANCZOS))
        del flat
    except (OSError, SyntaxError, ValueError) as exc:  # Pillow raises SyntaxError for a damaged PNG.
        return str(exc) or repr(exc)
    marked = skin(picture, alpha)
    height, width = marked.shape
    _, core, _ = lines(picture, [(0, 0, width, height)])
    core &= marked
    # The part with the most lines, uncut in size, beside the whole picture with its mark.
    dense = cv2.boxFilter(core.astype(np.float32), -1, (SIDE, SIDE), normalize=False, borderType=cv2.BORDER_CONSTANT)
    y, x = np.unravel_index(int(dense.argmax()), dense.shape)
    top, left = (int(np.clip(v - SIDE // 2, 0, max(0, n - SIDE))) for v, n in ((y, height), (x, width)))
    shown = picture.copy()
    shown[~marked] = shown[~marked] // 4 + 190
    whole, view = Image.fromarray(shown), Image.new("RGB", (2 * SIDE + 6, SIDE), "white")
    whole.thumbnail((SIDE, SIDE))
    view.paste(whole, (0, 0))
    view.paste(Image.fromarray(picture[top:top + SIDE, left:left + SIDE]), (SIDE + 6, 0))
    mask = Image.fromarray(marked.astype(np.uint8) * 255).resize((max(1, width // SMALL), max(1, height // SMALL)), Image.BOX)
    return float(marked.mean()), 1000 * float(core.sum()) / max(1, int(marked.sum())), mask, view


def sheet(rows, views, path):
    """The best, the worst chosen, and the best left out, so that both limits can be judged."""
    page = Image.new("RGB", (2 * (2 * SIDE + 20), (len(rows) + 1) // 2 * (SIDE + 22)), "white")
    pen = ImageDraw.Draw(page)
    for k, row in enumerate(rows):
        x, y = k % 2 * (2 * SIDE + 20), k // 2 * (SIDE + 22)
        with Image.open(views / f"{row['number']:05d}.jpg") as view:
            page.paste(view, (x, y + 16))
        pen.text((x, y + 2), f"{row['number']}  {'O' if row['chosen'] else 'X'}  lines {row['lines']:.1f}  skin {row['skin']:.0%}", fill="black")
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
    p.add_argument("--out", type=Path, required=True, help="A new folder")
    p.add_argument("--only", metavar="RULE", help="Only paths this regular expression matches")
    p.add_argument("--resolution", type=int, default=3072, help="Judge the pictures at this training area (default 3072)")
    p.add_argument("--least-lines", type=float, default=20, metavar="N", help="Line pixels per 1,000 pixels of skin (default 20)")
    p.add_argument("--least-skin", type=float, default=.03, metavar="SHARE", help="Share of the picture that is skin (default 0.03)")
    p.add_argument("--background", default="white")
    p.add_argument("--workers", type=int)
    a = p.parse_args(argv)
    try:
        ImageColor.getrgb(a.background)
    except ValueError as exc:
        p.error(f"--background: {exc}")
    root = Path(os.path.abspath(a.folder.expanduser()))
    root = root.parent.resolve() / root.name  # The same paths as in survey.py.
    if not root.is_dir():
        p.error(f"{root} is not a folder")
    if a.out.exists():
        p.error(f"{a.out} exists already. Choose a new folder")
    paths = sorted(f for f in walk(root) if f.suffix.lower() in SUFFIXES and (a.only is None or re.search(a.only, str(f))))
    if not paths:
        p.error("no pictures")
    Image.MAX_IMAGE_PIXELS = None
    sizes = []
    for f in spread(paths, 200):
        try:
            with Image.open(f) as image:
                sizes.append(math.prod(image.size))
        except OSError:
            pass
    # Each worker also holds about 100 bytes per training pixel for the filters.
    mean = max(sizes, default=0) + 100 / prefetch.PIXEL * a.resolution ** 2
    workers = a.workers or prefetch.plan(mean)[0]
    views = a.out / "views"
    views.mkdir(parents=True)
    rows, broken = [], []
    with ProcessPoolExecutor(max(1, workers), multiprocessing.get_context("spawn")) as pool:
        jobs = ((str(f), a.resolution, a.background) for f in paths)
        for number, (f, got) in enumerate(zip(paths, pool.map(look, jobs)), 1):
            if isinstance(got, str):
                broken.append((f, got))
                continue
            share, found, mask, view = got
            chosen = share >= a.least_skin and found >= a.least_lines
            rows.append(dict(path=str(f), number=number, skin=share, lines=found, chosen=chosen))
            view.save(views / f"{number:05d}.jpg", quality=90)
            if chosen:
                mask.save(a.out / f"{number:05d}.png")
            if number % 100 == 0:
                print(f"{number}/{len(paths)}", flush=True)
    for f, why in broken[:5]:
        print(f"⚠ 열지 못함 ({len(broken)}장 중): {f}: {why}")
    if not rows:
        return 1
    rows.sort(key=lambda r: -r["lines"])
    taken, left = [r for r in rows if r["chosen"]], [r for r in rows if not r["chosen"]]
    (a.out / "focus.json").write_text(json.dumps({r["path"]: f"{r['number']:05d}.png" for r in taken}, indent=1, ensure_ascii=False))
    (a.out / "scores.tsv").write_text("number\tchosen\tlines\tskin\tpath\n" + "".join(
        f"{r['number']}\t{'O' if r['chosen'] else 'X'}\t{r['lines']:.1f}\t{r['skin']:.3f}\t{r['path']}\n" for r in rows))
    sheet(spread(taken, 16) + left[:8], views, a.out / "sheet.jpg")
    print(f"이미지 {len(rows)}장 중 {len(taken)}장에 표시했습니다. 표시한 그림에서 피부는 평균 "
          f"{sum(r['skin'] for r in taken) / max(1, len(taken)):.0%}입니다.")
    for weight in (2, 3, 4):
        share = sum(weight * r["skin"] / (1 + (weight - 1) * r["skin"]) for r in taken) / max(1, len(taken))
        print(f"  {weight}배로 세면 표시한 그림의 학습량 중 피부 몫은 약 {share:.0%}")
    print(f"눈으로 확인할 그림: {a.out / 'sheet.jpg'} (O 표시함, X 표시 안 함. 왼쪽은 찾은 피부, 오른쪽은 줄이지 않은 일부)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
