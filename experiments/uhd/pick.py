"""Work out how many images of each skin to train on, and which ones.

A skin's images are taken in this order, so that any limit keeps the most varied ones:
  1. one image of every scene (the file names without their frame numbers)
  2. frames that differ a lot from those already taken, then smaller and smaller differences
  3. never the frames that look the same as one already taken, unless --level 0
At every step the kind of picture with the fewest images so far goes first, and within it the scene
with the fewest. A quarter of each skin (the share of the highest resolution in --schedule) is
taken from the originals that are larger than the next resolution, as far as the skin has them.

Captions and tags are never looked at. An image is left out only for the limit or for looking the same as
another one, and the report counts both. Only reads the images. --link makes a new folder of links to the chosen ones.
"""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import json
import math
import os
from pathlib import Path
import re
import shlex
from statistics import median
import sys
import time

import numpy as np

from rs_moss.schedule import grouping, parse
from survey import CAPTIONS, FRAME, LEVELS, area, novelty, probe, sheet, thumb, title, walk
from tune import ROOT, SUFFIXES

KIND = r"^.+?_\d+(?:_[A-Za-z](?=_))?_([^_\d]+)"  # alice_01_cutscene_0001: the word after the outfit number.
STEPS = (1.0, *reversed(LEVELS))  # A scene's first image, then large to small differences.
NAMES = ("장면마다 1장", "큰 변화", "표정 같은 작은 변화", "옅은 변화", "거의 같은 프레임")


def measure(scenes, path):
    """Set i["new"] for every image. Scores of an earlier run are read from the file at path."""
    saved = json.loads(path.read_text()) if path.is_file() else {}
    todo = [s for s in scenes if any(saved.get(str(i["path"]), [])[:2] != [i["bytes"], len(s)] for i in s)]
    print(f"장면 {len(scenes)}개 중 {len(todo)}개의 그림 {sum(map(len, todo))}장을 읽습니다", flush=True)
    with ThreadPoolExecutor(8) as pool:
        path.parent.mkdir(parents=True, exist_ok=True)
        start = wrote = time.monotonic()
        for number, scene in enumerate(todo, 1):
            scores = novelty(np.stack(list(pool.map(thumb, scene))), pool) if len(scene) > 1 else [1.0]
            for i, score in zip(scene, scores):
                saved[str(i["path"])] = [i["bytes"], len(scene), round(float(score), 4)]
            if number == len(todo) or time.monotonic() - wrote > 60:  # Goes on from here if it is stopped.
                partial = path.with_suffix(".tmp")
                partial.write_text(json.dumps(saved, ensure_ascii=False))
                partial.replace(path)
                wrote = time.monotonic()
                print(f"  장면 {number}/{len(todo)}, {(wrote - start) / 60:.0f}분", flush=True)
    for scene in scenes:
        for i in scene:
            i["new"] = saved[str(i["path"])][2]
            i["step"] = next((n for n, level in enumerate(STEPS) if i["new"] >= level), len(STEPS))


def fair(images):
    """One skin's images in the order to take them."""
    out, had = [], Counter()
    for step in range(len(STEPS) + 1):
        left = defaultdict(lambda: defaultdict(list))
        for i in sorted((i for i in images if i["step"] == step), key=lambda i: (-i["new"], str(i["path"]))):
            left[i["kind"]][i["scene"]].append(i)
        while left:
            kind = min(left, key=lambda k: (had[k], k))
            scene = min(left[kind], key=lambda s: (had[kind, s], str(s)))
            out.append(left[kind][scene].pop(0))
            had[kind] += 1
            had[kind, scene] += 1
            if not left[kind][scene]:
                del left[kind][scene]
            if not left[kind]:
                del left[kind]
    return out


def take(order, cap, share, large):
    """The first images of the order, after as many large ones as the highest resolution will train."""
    first = [i for i in order if area(i) > large][:math.ceil(min(cap, len(order)) * share)]
    chosen = {id(i) for i in first}
    chosen |= {id(i) for i in [i for i in order if id(i) not in chosen][:cap - len(first)]}
    return [i for i in order if id(i) in chosen]


def facts(skin, picked, share, large):
    """What a limit keeps of one skin."""
    turns = len(picked) * share
    return dict(
        picked=picked, capped=len(picked) < len(skin["order"]), turns=turns,
        shown=min(turns, sum(area(i) > large for i in picked)),
        scenes=len({i["scene"] for i in picked}),
        changes=sum(i["step"] <= 1 for i in picked),
        kinds=Counter(i["kind"] for i in picked))


def row(cap, skins, share, large):
    found = [facts(s, take(s["order"], cap, share, large), share, large) for s in skins.values()]
    kinds = sum((f["kinds"] for f in found), Counter())
    return dict(
        cap=cap, found=found, total=sum(len(f["picked"]) for f in found), capped=sum(f["capped"] for f in found),
        scenes=sum(f["scenes"] < s["scenes"] for f, s in zip(found, skins.values())),
        changes=sum(f["changes"] < s["changes"] for f, s in zip(found, skins.values())),
        kinds=" · ".join(f"{k} {n}" for k, n in sorted(kinds.items())[:6]),
        turns=sum(f["turns"] for f in found), shown=sum(f["shown"] for f in found))


def link(root, picked, folder):
    for i in picked:
        for source in (i["path"], *(i["path"].with_suffix(e) for e in CAPTIONS)):
            target = folder / source.relative_to(root)
            if source.is_file() and not target.is_symlink():  # x.png and x.jpg share x.txt.
                target.parent.mkdir(parents=True, exist_ok=True)
                target.symlink_to(source)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("path", type=Path, help="Folder with the images of one data set")
    p.add_argument("--group", required=True, metavar="RULE", help="The skins: the --schedule-group pattern or listing")
    p.add_argument("--kind", default=KIND, metavar="REGEX",
                   help="Finds the kind of picture (standing, cutscene, ...) in a file name. Default: the word after the outfit number")
    p.add_argument("--cap", type=int, metavar="N", help="Take at most N images of each skin and list them")
    p.add_argument("--level", type=float, default=LEVELS[0], metavar="SHARE",
                   help="Leave out frames that differ less than this from a taken one. 0.012 (default) only drops swaying and "
                        "compression, 0.04 also faint changes such as a blush, 0.15 also expressions. 0 drops none")
    p.add_argument("--schedule", default="2560:75%,3072:25%", help="The training schedule")
    p.add_argument("--link", type=Path, metavar="FOLDER", help="With --cap: make this new folder with links to the chosen images and captions")
    a = p.parse_args(argv)
    root = Path(os.path.abspath(a.path.expanduser()))
    root = root.parent.resolve() / root.name  # A linked data set keeps the paths survey.py listed for its parent folder.
    try:
        find_skin, find_kind = grouping(a.group), re.compile(a.kind)
        sizes = sorted(parse(a.schedule))
    except (OSError, ValueError, re.error) as exc:
        p.error(str(exc))
    if not root.is_dir():
        p.error(f"폴더가 없습니다: {root}")
    if a.cap is not None and a.cap < 1 or a.link and a.cap is None:
        p.error("--cap takes a number from 1, and --link needs it")
    target = a.link and a.link.expanduser().resolve()
    if target and (target.is_file() or target.is_dir() and any(target.iterdir()) or root.resolve() in (target, *target.parents)):
        p.error("--link: give a new folder outside the images")
    runs = Path(os.environ.get("MOSS_RUNS", ROOT / "runs")).resolve()
    # The highest resolution only shows more of an original that is larger than the next one.
    large = sizes[-2][0] ** 2 if len(sizes) > 1 else math.inf
    share = sizes[-1][1] / sum(w for _, w in sizes) if len(sizes) > 1 else 0

    with ThreadPoolExecutor(8) as pool:
        found = list(pool.map(probe, (f for f in walk(root) if f.suffix.lower() in SUFFIXES)))
    images = [i for i in found if "size" in i]
    scenes, lost = defaultdict(list), []
    for i in images:
        frame, kind = FRAME.match(i["path"].stem), find_kind.search(i["path"].stem)
        i["skin"] = find_skin(i["path"])
        i["kind"] = kind and (kind[1] if kind.groups() else kind[0]).casefold()
        i["scene"] = (str(i["path"].parent), frame[1] if frame else i["path"].stem)
        if i["skin"] is None or not i["kind"]:
            lost.append(i)
        scenes[i["scene"]].append((int(frame[2]) if frame else 0, str(i["path"]), i))
    print(f"# {root}\n이미지 {len(images)}장" + f", 열 수 없는 파일 {len(found) - len(images)}개" * (len(found) > len(images)))
    if lost or not images:
        print(f"✗ 스킨(--group)이나 종류(--kind)를 알 수 없는 이미지 {len(lost)}장:")
        print("\n".join(f"  {i['path'].relative_to(root)}: 스킨 {i['skin'] and title(i['skin'])}, 종류 {i['kind']}" for i in lost[:10]))
        return 2
    measure([[i for *_, i in sorted(s, key=lambda x: x[:2])] for s in scenes.values()], runs / "differences.json")

    skins = defaultdict(lambda: dict(images=[]))
    for i in images:
        skins[i["skin"]]["images"].append(i)
    for s in skins.values():
        s["order"] = fair([i for i in s["images"] if i["new"] >= a.level])
        s["scenes"] = len({i["scene"] for i in s["images"]})
        s["changes"] = sum(i["step"] <= 1 for i in s["order"])

    print(f"\n## 종류 (--kind {shlex.quote(a.kind)}). 장수, 장면 수, 가운데 크기(백만 화소), {sizes[-2][0] if share else 0}²보다 큰 장수")
    for kind in sorted({i["kind"] for i in images}):
        part = [i for i in images if i["kind"] == kind]
        print(f"  {kind}: {len(part)}장, 장면 {len({i['scene'] for i in part})}개, {median(map(area, part)) / 1e6:.1f}, "
              f"{sum(area(i) > large for i in part)}장")
    steps = Counter(i["step"] for i in images)
    print("\n## 서로 다른 정도. 장면 안에서 가장 다른 그림부터 뽑았을 때\n  "
          + ", ".join(f"{name} {steps[n]}장" for n, name in enumerate(NAMES)))
    usable = sorted(len(s["order"]) for s in skins.values())
    totals = sorted(len(s["images"]) for s in skins.values())
    print(f"  스킨 {len(skins)}개. 스킨당 전체 {totals[0]}~{totals[-1]}장 (가운데 {median(totals):g}), "
          f"기준 {a.level:.1%} 이상 다른 것만 {usable[0]}~{usable[-1]}장 (가운데 {median(usable):g})")

    def at(q, values):
        return values[min(len(values) - 1, len(values) * q // 100)]

    # A middle skin's worth, but enough for the scenes and large changes of nine skins in ten.
    start = max(at(50, usable), at(90, sorted(s["changes"] for s in skins.values())))
    caps = sorted({at(q, usable) for q in (10, 25, 50, 75, 90, 100)} | {start} | ({a.cap} if a.cap else set()))
    rows = {cap: row(cap, skins, share, large) for cap in caps}
    print("\n## 스킨당 상한별 결과\n  상한 | 전체 장수 | 상한에 걸린 스킨 | 장면이 빠진 스킨 | 큰 변화가 빠진 스킨 | 종류별 장수"
          + f" | {sizes[-1][0]}² 차례 중 실제로 더 크게 학습" * bool(share))
    for cap, r in rows.items():
        mark = "▶" if cap == a.cap else "*" if cap == start else " "
        print(f"{mark} {cap} | {r['total']} | {r['capped']} | {r['scenes']} | {r['changes']} | {r['kinds']}"
              + f" | {r['turns']:.0f}번 중 {r['shown']:.0f}번" * bool(share))
    print(f"  * 출발점 {start}: 가운데 스킨이 가진 만큼이고, 스킨 90%에서 장면과 큰 변화가 모두 들어가는 값. 학습으로 확인한 값은 아닙니다")
    if a.cap is None:
        print(f"상한을 정하면: python pick.py {shlex.quote(str(root))} --group {shlex.quote(a.group)} --cap <상한>")
        return 0

    result = rows[a.cap]
    lines = ["스킨\t전체\t쓸 수 있음\t뽑음\t장면\t큰 변화\t" + (f"{sizes[-1][0]}² 차례 중 더 크게\t" if share else "") + "종류별 뽑음/전체"]
    short = []
    for (key, s), f in zip(skins.items(), result["found"]):
        kinds = Counter(i["kind"] for i in s["images"])
        if f["shown"] < f["turns"]:
            short.append(title(key))
        lines.append("\t".join([
            title(key), str(len(s["images"])), str(len(s["order"])), str(len(f["picked"])), f"{f['scenes']}/{s['scenes']}",
            f"{f['changes']}/{s['changes']}", *([f"{f['shown']:.1f}/{f['turns']:.1f}"] if share else []),
            ", ".join(f"{k} {f['kinds'][k]}/{n}" for k, n in sorted(kinds.items()))]))
    runs.mkdir(parents=True, exist_ok=True)
    (runs / "picks.tsv").write_text("\n".join(lines) + "\n", encoding="utf-8")
    picked = [i for f in result["found"] for i in f["picked"]]
    (runs / "picks.json").write_text(json.dumps(sorted(str(i["path"]) for i in picked), indent=0, ensure_ascii=False))
    usable = sum(usable)
    print(f"\n## 상한 {a.cap}: {len(images)}장 중 {len(picked)}장. 빠진 이유: 거의 같은 프레임(차이 {a.level:.1%} 미만) {len(images) - usable}장, "
          f"상한을 넘음 {usable - len(picked)}장. 캡션과 태그는 보지 않습니다")
    by_size = sorted(range(len(skins)), key=lambda n: len(list(skins.values())[n]["images"]))
    for n in sorted({by_size[0], by_size[len(by_size) // 2], by_size[-1]}):
        print("  " + lines[n + 1].replace("\t", " | "))
    if short:
        print(f"⚠ {sizes[-2][0]}²보다 큰 그림이 모자란 스킨 {len(short)}개. 이 스킨들의 {sizes[-1][0]}² 차례 일부는 {sizes[-2][0]}²와 똑같이 학습됩니다: "
              + ", ".join(short[:8]) + " …" * (len(short) > 8))
    shown = sheet(root, {k: f["picked"] for k, f in zip(skins, result["found"])}, runs / "picks.jpg", columns=12, side=160,
                  choose=lambda group, limit: group[:limit])
    print(f"스킨별 표: {runs / 'picks.tsv'}\n뽑은 목록: {runs / 'picks.json'}\n"
          f"미리보기: {runs / 'picks.jpg'} (한 줄이 한 스킨, 왼쪽부터 뽑는 순서): " + ", ".join(map(title, shown)))
    if target:
        link(root, picked, target)
        print(f"링크 폴더: {target}. 원본은 그대로입니다. 캐시가 이 폴더에 쌓입니다. 이 폴더로 survey.py의 --captions, --group, --write를 다시 하세요")
    return 0


if __name__ == "__main__":
    sys.exit(main())
