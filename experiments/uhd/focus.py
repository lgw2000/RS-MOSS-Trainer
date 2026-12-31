"""Mark skin that shows faint lines such as veins, for train.py --focus.

Reads the pictures only, never captions. Writes a new folder with one mask per chosen picture (grey: skin,
white: the lines on it), focus.json, scores.tsv for every picture and sheet.jpg to check by eye. Both are
guesses: tight pale clothes can pass for skin, and a line that only darkens the skin is not found.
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

import cv2
import numpy as np
import torch
from PIL import Image, ImageColor, ImageDraw

from check_detail import fit
from rs_moss.focus import GREY
from rs_moss.skin import Skin, weights

SMALL = 8  # Masks are stored at 1/8 of the training size.
SIDE = 420
WIDE = 13  # A line is marked this wide at half size, so that it fills the 16 pixel latents it runs through.
MOST = .3  # At most this share of the skin is marked as lines, the longest and clearest first.


def inside(x, on, sigma):
    """x blurred with only the pixels that are on."""
    share = cv2.GaussianBlur(on, (0, 0), sigma)
    return cv2.GaussianBlur(x * on[..., None], (0, 0), sigma) / np.maximum(share, 1e-3)[..., None]


def bars(sigma=1.4, long=3, turns=10):
    """Filters for a thin line in every direction."""
    reach = int(np.ceil(3 * long * sigma))
    y, x = np.mgrid[-reach:reach + 1, -reach:reach + 1].astype(np.float32)
    out = []
    for angle in np.arange(turns) * np.pi / turns:
        along, across = x * np.cos(angle) + y * np.sin(angle), y * np.cos(angle) - x * np.sin(angle)
        k = (1 - across ** 2 / sigma ** 2) * np.exp(-across ** 2 / 2 / sigma ** 2 - along ** 2 / 2 / (long * sigma) ** 2)
        k -= k.mean()
        out.append(k / np.abs(k).sum() * 2)
    return out


def veins(picture, marked, high=5.5, low=3.5, shortest=40):
    """(lines, how clear they are) in a picture at half its training size: bluer or pinker than the skin beside them.

    Shading and folds change the colour of skin along one direction, which is measured in the picture and left
    out. White highlights and wet streaks lighten red and green together, veins at most one of them.
    Clear means: times the usual noise of this skin.
    """
    x, grow = picture.astype(np.float32), np.ones((13, 13), np.uint8)
    on = cv2.erode(marked.astype(np.uint8), np.ones((9, 9), np.uint8)).astype(np.float32)
    for near, far in ((.7, 3), (2, 8)):  # Outlines, straps and tattoos: whatever differs much from its surroundings.
        strong = (np.abs(inside(x, on, near) - inside(x, on, far)).max(-1) > 14) & (on > 0)
        on *= 1 - cv2.dilate(strong.astype(np.uint8), grow)
    clear, wider = np.zeros(marked.shape, np.float32), None
    for scale in (4, 2, 1):  # 4 is only there to compare with.
        size = marked.shape[1] // scale, marked.shape[0] // scale
        y, part = (cv2.resize(v, size, interpolation=cv2.INTER_AREA) for v in (x, on))
        part = (part > .99).astype(np.float32)
        core = cv2.erode(part, np.ones((5, 5), np.uint8)) > 0
        if core.sum() < 500:
            wider = None if scale > 2 else wider
            continue
        ground = inside(y, part, 12)
        fine = (y - ground) * part[..., None]
        soft = (ground - inside(y, part, 40))[core]  # Too wide for veins, which would pass for shading if there are many.
        shading = np.linalg.eigh(soft.T @ soft / len(soft) + GREYISH)[1][:, -1]
        blue = np.array((-.5, -.5, 1))
        blue -= shading * (shading @ blue)
        red, green, fine = fine[..., 0], fine[..., 1], (fine @ (blue / np.linalg.norm(blue))).astype(np.float32)
        red = np.where(y[..., 0] > 250, green, red)  # Red that is full already cannot get lighter.
        most, least, lit = np.full(fine.shape, -np.inf, np.float32), np.full(fine.shape, np.inf, np.float32), np.zeros(fine.shape, np.float32)
        for bar in BARS:
            got, r, g = (cv2.filter2D(v, -1, bar, borderType=cv2.BORDER_CONSTANT) for v in (fine, red, green))
            lit = np.where(got > most, np.minimum(r, g), lit)
            most, least = np.maximum(most, got), np.minimum(least, got)
        middle = np.median(most[core])
        noise = max(.15, 1.4826 * np.median(np.abs(most[core] - middle)))
        beside = cv2.dilate(-least, np.ones((9, 9), np.uint8))  # Beside a drop of sweat is a weaker line of the other sign.
        before, wider = wider, most
        if before is None:
            continue
        # A bend in the shading grows with the width it is measured over. A line does not.
        line = core & (most > .8 * beside) & (lit < .25 * most) & (cv2.resize(before, size, interpolation=cv2.INTER_LINEAR) < BEND * most)
        got = np.where(line, (most - middle) / noise, 0).astype(np.float32)
        clear = np.maximum(clear, cv2.resize(got, marked.shape[::-1], interpolation=cv2.INTER_LINEAR))
    count, label, box, _ = cv2.connectedComponentsWithStats((clear > low).astype(np.uint8), connectivity=8)
    seeds = np.bincount(label.ravel(), (clear > high).ravel(), count)
    keep = (seeds >= shortest / 2) & (np.hypot(box[:, cv2.CC_STAT_WIDTH], box[:, cv2.CC_STAT_HEIGHT]) >= shortest)
    keep[0] = False
    return keep[label], clear


BARS = bars()
BEND = 1.5
GREYISH = np.full((3, 3), .3, np.float32)  # Without any shading, take it for grey.


def strongest(core, depth, within):
    """The lines with the largest sum of depth, widened, as many as fit into MOST of the skin. Of the last one, its deepest part."""
    count, label = cv2.connectedComponents(core.astype(np.uint8), connectivity=8)
    y, x = np.nonzero(core)
    line, deep = label[y, x], depth[y, x]
    total = np.bincount(line, deep, count)
    order = np.lexsort((-deep, line, -total[line]))
    brush = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (WIDE, WIDE))
    best, low, high = np.zeros(core.shape, bool), 0, len(order)
    while low < high:
        middle = (low + high + 1) // 2
        first = np.zeros(core.shape, np.uint8)
        first[y[order[:middle]], x[order[:middle]]] = 1
        wide = (cv2.dilate(first, brush) > 0) & within
        if wide.sum() <= MOST * within.sum():
            best, low = wide, middle
        else:
            high = middle - 1
    return best


def ready(path):
    """In every worker: the network that finds skin."""
    global FINDER
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    FINDER = Skin(path)


def look(job):
    """One picture at its training size: (skin share, lines per 1,000 pixels of skin, marked lines per skin, mask, view), or the error."""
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
    marked = cv2.resize(FINDER(picture), half, interpolation=cv2.INTER_LINEAR) > 0
    marked &= cv2.resize(alpha, half, interpolation=cv2.INTER_AREA) > 127
    core, clear = veins(small, marked)
    lined = strongest(core, clear, marked)
    share, found = float(marked.mean()), 1000 * float(core.sum()) / max(1, int(marked.sum()))
    painted = float(lined.sum()) / max(1, int(marked.sum()))
    mask = Image.fromarray(np.where(lined, np.uint8(255), np.uint8(GREY) * marked)).resize(
        (max(1, width // SMALL), max(1, height // SMALL)), Image.BOX)
    marked, lined = (cv2.resize(v.astype(np.uint8), (width, height), interpolation=cv2.INTER_NEAREST) > 0 for v in (marked, lined))
    # The whole picture with its skin, the part with the most marked lines in full size, and the same part with the marks.
    dense = cv2.boxFilter(lined.astype(np.float32), -1, (SIDE, SIDE), normalize=False, borderType=cv2.BORDER_CONSTANT)
    y, x = np.unravel_index(int(dense.argmax()), dense.shape)
    top, left = (int(np.clip(v - SIDE // 2, 0, max(0, n - SIDE))) for v, n in ((y, height), (x, width)))
    shown = picture.copy()
    shown[~marked] = shown[~marked] // 4 + 190
    whole, view = Image.fromarray(shown), Image.new("RGB", (3 * SIDE + 12, SIDE), "white")
    whole.thumbnail((SIDE, SIDE))
    view.paste(whole, (0, 0))
    part, on = picture[top:top + SIDE, left:left + SIDE], lined[top:top + SIDE, left:left + SIDE]
    view.paste(Image.fromarray(part), (SIDE + 6, 0))
    rim = on & (cv2.erode(on.astype(np.uint8), np.ones((3, 3), np.uint8)) == 0)
    view.paste(Image.fromarray(np.where(rim[..., None], np.uint8((0, 70, 255)), part)), (2 * SIDE + 12, 0))
    return share, found, painted, mask, view


def sheet(rows, views, path):
    """The best, the worst chosen, and the best left out, so that both limits can be judged."""
    page = Image.new("RGB", (2 * (3 * SIDE + 30), (len(rows) + 1) // 2 * (SIDE + 22)), "white")
    pen = ImageDraw.Draw(page)
    for k, row in enumerate(rows):
        x, y = k % 2 * (3 * SIDE + 30), k // 2 * (SIDE + 22)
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
    p.add_argument("--least-lines", type=float, default=3, metavar="N", help="Line pixels per 1,000 pixels of skin (default 3)")
    p.add_argument("--least-skin", type=float, default=.03, metavar="SHARE", help="Share of the picture that is skin (default 0.03)")
    p.add_argument("--background", default="white")
    p.add_argument("--workers", type=int)
    p.add_argument("--dinov3", type=Path, help="The weights that find skin, if they cannot be downloaded")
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
    workers = max(1, a.workers or prefetch.plan(mean)[0])
    try:
        finder = weights(a.dinov3)
    except (OSError, ValueError) as exc:
        p.error(f"--dinov3: {exc}")
    views = a.out / "views"
    views.mkdir(parents=True)
    rows, broken = [], []
    jobs = ((str(f), a.resolution, a.background) for f in paths)
    if workers == 1:
        ready(finder)
    with (nullcontext() if workers == 1 else ProcessPoolExecutor(workers, multiprocessing.get_context("spawn"), ready, (finder,))) as pool:
        for number, (f, got) in enumerate(zip(paths, (pool.map if pool else map)(look, jobs)), 1):
            if isinstance(got, str):
                broken.append((f, got))
                continue
            share, found, line, mask, view = got
            chosen = share >= a.least_skin and found >= a.least_lines
            rows.append(dict(path=str(f), number=number, skin=share, lines=found, marked=line, chosen=chosen))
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
    (a.out / "scores.tsv").write_text("number\tchosen\tlines\tskin\tmarked\tpath\n" + "".join(
        f"{r['number']}\t{'O' if r['chosen'] else 'X'}\t{r['lines']:.1f}\t{r['skin']:.3f}\t{r['marked']:.3f}\t{r['path']}\n" for r in rows))
    sheet(spread(taken, 16) + left[:8], views, a.out / "sheet.jpg")
    print(f"이미지 {len(rows)}장 중 {len(taken)}장에 표시했습니다. 표시한 그림에서 피부는 평균 "
          f"{sum(r['skin'] for r in taken) / max(1, len(taken)):.0%}입니다.")
    print(f"피부 중 핏줄로 표시한 자리는 평균 {sum(r['marked'] for r in taken) / max(1, len(taken)):.0%}입니다(상한 {MOST:.0%}).")
    print(f"눈으로 확인할 그림: {a.out / 'sheet.jpg'} (O 표시함, X 표시 안 함. 왼쪽부터 찾은 피부, 줄이지 않은 일부, 같은 곳에서 핏줄로 표시한 자리)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
