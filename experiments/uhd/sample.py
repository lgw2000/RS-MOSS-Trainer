"""Draw a fixed number of images of each skin at random, larger originals for the highest resolution.

  1. Every skin gets --count images. A skin with fewer gives all it has, and the report says how many are missing.
  2. --schedule sets how many of them are for the highest resolution (2560:75%,3072:25% makes it a quarter).
  3. Those are drawn first, from the originals that are larger than the next resolution: the larger, the likelier,
     up to the highest resolution.
     The rest is drawn from all that is left, where such large originals are less likely the larger they are.
train.py --schedule-by size then trains the largest of the drawn images of each skin at the highest resolution.

Pictures are not compared, and captions are never read. The same --seed draws the same images, and a higher --count
mostly adds to them. Only reads the images. --link makes a new folder of links to the drawn ones.
"""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import json
import math
import os
from pathlib import Path
import random
import re
import shlex
import sys

from pick import KIND, link
from rs_moss.schedule import grouping, parse
from survey import area, probe, title, walk
from tune import ROOT, SUFFIXES

COUNTS = (25, 50, 75, 100, 150, 200, 300)


def draw(images, count, share, large, top):
    """count of one skin's images. i["luck"] holds a fixed random number for each of the two draws."""
    def first(some, weight, n, turn):  # Weighted drawing without putting back (Efraimidis and Spirakis).
        return sorted(some, key=lambda i: (math.log(i["luck"][turn]) / weight(i), str(i["path"])), reverse=True)[:n]

    count = min(count, len(images))
    # More pixels than the highest resolution shows do not make an image more useful.
    high = first([i for i in images if area(i) > large], lambda i: min(area(i), top), math.ceil(count * share), 0)
    taken = {id(i) for i in high}
    return high + first([i for i in images if id(i) not in taken], lambda i: min(1, large / area(i)), count - len(high), 1)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("path", type=Path, help="Folder with the images of one data set")
    p.add_argument("--group", required=True, metavar="RULE", help="The skins: the --schedule-group pattern or listing")
    p.add_argument("--count", type=int, metavar="N", help="Images of each skin. Without it, several numbers are compared")
    p.add_argument("--schedule", default="2560:75%,3072:25%", help="The training schedule")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--kind", default=KIND, metavar="REGEX", help="Finds the kind of picture in a file name, for the report only")
    p.add_argument("--link", type=Path, metavar="FOLDER", help="With --count: make this new folder with links to the drawn images and captions")
    a = p.parse_args(argv)
    root = Path(os.path.abspath(a.path.expanduser()))
    root = root.parent.resolve() / root.name  # A linked data set keeps the paths survey.py listed for its parent folder.
    try:
        find_skin, find_kind, sizes = grouping(a.group), re.compile(a.kind), sorted(parse(a.schedule))
    except (OSError, ValueError, re.error) as exc:
        p.error(str(exc))
    if not root.is_dir():
        p.error(f"폴더가 없습니다: {root}")
    if a.count is not None and a.count < 1 or a.link and a.count is None:
        p.error("--count takes a number from 1, and --link needs it")
    target = a.link and a.link.expanduser().resolve()
    if target and (target.is_file() or target.is_dir() and any(target.iterdir()) or root.resolve() in (target, *target.parents)):
        p.error("--link: give a new folder outside the images")
    runs = Path(os.environ.get("MOSS_RUNS", ROOT / "runs")).resolve()
    top = sizes[-1][0] ** 2
    large, share = (sizes[-2][0] ** 2, sizes[-1][1] / sum(w for _, w in sizes)) if len(sizes) > 1 else (math.inf, 0)

    with ThreadPoolExecutor(8) as pool:
        found = list(pool.map(probe, (f for f in walk(root) if f.suffix.lower() in SUFFIXES)))
    images, skins = [i for i in found if "size" in i], defaultdict(list)
    for i in images:
        kind = find_kind.search(i["path"].stem)
        i["kind"] = kind and (kind[1] if kind.groups() else kind[0]) or "?"
        rng = random.Random(f"{a.seed} {i['path'].relative_to(root)}")
        i["luck"] = 1 - rng.random(), 1 - rng.random()  # Never 0.
        skins[find_skin(i["path"])].append(i)
    print(f"# {root}\n이미지 {len(images)}장" + f", 열 수 없는 파일 {len(found) - len(images)}개" * (len(found) > len(images)))
    lost = skins.pop(None, [])
    if lost or not images:
        print(f"✗ 스킨(--group)을 알 수 없는 이미지 {len(lost)}장:")
        print("\n".join(f"  {i['path'].relative_to(root)}" for i in lost[:10]))
        if a.group.endswith(".json"):
            print("  목록을 다른 경로에서 만들었다면 이 폴더로 survey.py --captions --save-groups를 다시 하세요")
        return 2
    if target and any(target.is_relative_to(f) for f in {i["path"].parent.resolve() for i in images}):
        p.error("--link: give a new folder outside the images")
    if "/" not in a.group and not a.group.endswith(".json"):
        split = [title(name) for name, n in Counter(name for _, name in skins).items() if n > 1]
        if split:
            print(f"⚠ 여러 폴더에 나뉜 스킨 {len(split)}개는 폴더마다 따로 뽑습니다: {', '.join(split[:8])}. "
                  "합치려면 survey.py --captions --save-groups로 만든 목록이나 '/'가 든 규칙을 쓰세요")
    held = sorted(map(len, skins.values()))
    print(f"스킨 {len(skins)}개, 스킨당 {held[0]}~{held[-1]}장 (가운데 {held[len(held) // 2]})")

    print("\n## 스킨당 장수별 결과\n  스킨당 | 뽑는 장수(이 폴더의 1에포크 스텝) | 장수가 모자란 스킨 | 모자란 장수")
    for n in sorted({*COUNTS, *([a.count] if a.count else [])}):
        short = [n - h for h in held if h < n]
        print(f"{'▶' if n == a.count else ' '} {n} | {sum(min(n, h) for h in held)} | {len(short)} | {sum(short)}")
    if a.count is None:
        print(f"장수를 정하면: python sample.py {shlex.quote(str(root))} --group {shlex.quote(a.group)} --count <장수>")
        return 0

    drawn = {key: draw(group, a.count, share, large, top) for key, group in skins.items()}
    lines, few, gone = ["스킨\t전체\t뽑음\t모자람\t최고 해상도용 큰 그림\t종류별 뽑음/전체"], [], []
    for key, group in skins.items():
        some, need = drawn[key], math.ceil(len(drawn[key]) * share)
        big, had, kinds = sum(area(i) > large for i in some), Counter(i["kind"] for i in group), Counter(i["kind"] for i in some)
        few += [title(key)] * (big < need)
        gone += [title(key)] * (len(kinds) < len(had))
        lines.append("\t".join([title(key), str(len(group)), str(len(some)), str(a.count - len(some)), f"{min(big, need)}/{need}",
                                ", ".join(f"{k} {kinds[k]}/{n}" for k, n in sorted(had.items()))]))
    picked = [i for some in drawn.values() for i in some]
    runs.mkdir(parents=True, exist_ok=True)
    (runs / "samples.tsv").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (runs / "samples.json").write_text(json.dumps(sorted(str(i["path"]) for i in picked), indent=0, ensure_ascii=False))
    had, kinds = Counter(i["kind"] for i in images), Counter(i["kind"] for i in picked)
    print(f"\n## 스킨당 {a.count}장, 시드 {a.seed}: {len(images)}장 중 {len(picked)}장\n  종류별 뽑음/전체: "
          + ", ".join(f"{k} {kinds[k]}/{n}" for k, n in sorted(had.items())))

    def names(some):
        return ", ".join(some[:8]) + " …" * (len(some) > 8)

    if gone:
        print(f"⚠ 어떤 종류가 한 장도 안 뽑힌 스킨 {len(gone)}개: {names(gone)}")
    if few:
        print(f"⚠ {sizes[-2][0]}²보다 큰 그림이 모자란 스킨 {len(few)}개. 모자란 만큼은 {sizes[-1][0]}² 차례에도 {sizes[-2][0]}²와 똑같이 학습됩니다: {names(few)}")
    print(f"스킨별 표: {runs / 'samples.tsv'}\n뽑은 목록: {runs / 'samples.json'}")
    if target:
        link(root, picked, target)
        print(f"링크 폴더: {target}. 원본은 그대로입니다. 캐시가 이 폴더에 쌓입니다. 이 폴더로 survey.py의 --captions, --group, --write를 다시 하세요")
    return 0


if __name__ == "__main__":
    sys.exit(main())
