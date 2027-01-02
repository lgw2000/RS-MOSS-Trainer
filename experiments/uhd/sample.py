"""Draw a fixed number of images of each skin at random: large originals for the highest resolution, variety for the rest.

  1. Every skin gets --count images. A skin with fewer gives all it has, and the report says how many are missing.
     --repeat-short trains those more than once, until the skin reaches its number.
     --count-with 'interaction=150' gives the skins that have such a picture another number.
  2. --schedule sets how many of them are for the highest resolution (2560:75%,3072:25% makes it a quarter). Those come
     from the originals that are larger than the next resolution: the more a scene gains from it, the more of them.
  3. The rest goes to the scenes (file names without their frame numbers) with the fewest images so far.
  4. A scene that gives k images is cut into k equal stretches of frames, and each gives one at random.
train.py --schedule-by size then trains the largest of the drawn images of each skin at the highest resolution.

Pictures are not compared, and captions are never read. The same --seed draws the same images.
Only reads the images. --link makes a new folder of links to the drawn ones.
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
import unicodedata

from pick import KIND, link
from rs_moss.schedule import NAMES, censored, grouping, parse
from survey import FRAME, area, probe, title, walk
from tune import ROOT, SUFFIXES

COUNTS = (25, 40, 50, 60, 75, 100, 150, 200)
MANY = 5  # Repeats per epoch that deserve a warning.


def nfc(text):
    return unicodedata.normalize("NFC", str(text))  # macOS may write Korean names as separate letters.


def draw(scenes, count, share, large, top, rng):
    """count images of one skin. Every scene is a list in frame order."""
    count = min(count, sum(map(len, scenes)))
    big = [[area(i) > large for i in s] for s in scenes]
    # What a scene gains from the highest resolution on average. More pixels than that shows are no use.
    gain = [sum(min(area(i), top) - large for i in s if area(i) > large) / max(1, sum(b)) for s, b in zip(scenes, big)]
    up = [0] * len(scenes)  # Images of each scene for the highest resolution.

    def turn(had, room, cost):
        left = [n for n in range(len(scenes)) if had[n] < room[n]]
        if left:
            had[min(left, key=lambda n: (cost(n), rng.random()))] += 1
        return bool(left)

    for _ in range(math.ceil(count * share)):
        if not turn(up, list(map(sum, big)), lambda n: (up[n] + rng.random()) / gain[n]):
            break
    had = up[:]
    while sum(had) < count:
        turn(had, list(map(len, scenes)), lambda n: had[n])

    out = []
    for s, b, k, need in zip(scenes, big, had, up):
        parts = [range(j * len(s) // k, (j + 1) * len(s) // k) for j in range(k)]
        able = [j for j, part in enumerate(parts) if any(b[f] for f in part)]
        able = set(rng.sample(able, min(need, len(able))))
        frames = [rng.choice([f for f in part if b[f] or j not in able]) for j, part in enumerate(parts)]
        # Large frames that sit close together leave some stretches without one.
        lack = max(0, need - sum(b[f] for f in frames))
        frames = [f for f in frames if b[f]] + rng.sample([f for f in frames if not b[f]], k - sum(b[f] for f in frames) - lack)
        frames += rng.sample([f for f in range(len(s)) if b[f] and f not in frames], lack)
        out += [s[f] for f in sorted(frames)]
    return out


def times(some, count, rng):
    """How often to train each image so that the skin reaches count. They differ by one at most, at random."""
    every, more = divmod(max(count, len(some)), len(some))
    extra = set(rng.sample(range(len(some)), more))
    return [every + (n in extra) for n in range(len(some))]


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("path", type=Path, help="Folder with the images of one data set")
    p.add_argument("--group", default=NAMES, metavar="RULE",
                   help="The skins: a --schedule-group pattern or listing. Default: the file name up to the outfit number, across folders")
    p.add_argument("--count", type=int, metavar="N", help="Images of each skin. Without it, several numbers are compared")
    p.add_argument("--count-with", action="append", default=[], metavar="REGEX=N",
                   help="Take N images of each skin with a path that REGEX matches, below the data set folder. May be repeated, the first match counts")
    p.add_argument("--repeat-short", action="store_true", help="Repeat the images of a skin that has too few until it reaches its number")
    p.add_argument("--schedule", default="2560:75%,3072:25%", help="The training schedule")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--kind", default=KIND, metavar="REGEX", help="Finds the kind of picture in a file name, for the report only")
    p.add_argument("--link", type=Path, metavar="FOLDER", help="With --count: make this new folder with links to the drawn images and captions")
    a = p.parse_args(argv)
    root = Path(os.path.abspath(a.path.expanduser()))
    root = root.parent.resolve() / root.name  # A linked data set keeps the paths survey.py listed for its parent folder.
    try:
        find_skin, find_kind, sizes = grouping(a.group), re.compile(nfc(a.kind)), sorted(parse(a.schedule))
        special = [(re.compile(nfc(rule)), int(n)) for rule, _, n in (x.rpartition("=") for x in a.count_with)]
        if any(not rule.pattern or n < 1 for rule, n in special):
            raise ValueError("--count-with takes REGEX=N with a number from 1")
    except (OSError, ValueError, re.error) as exc:
        p.error(str(exc))
    if not root.is_dir():
        p.error(f"폴더가 없습니다: {root}")
    if a.count is not None and a.count < 1 or a.link and a.count is None:
        p.error("--count takes a number from 1, and --link needs it")
    if a.repeat_short and "/" not in a.group and not a.group.endswith(".json"):
        p.error("--repeat-short needs a --group rule with a slash. The linked images of a skin are in several folders")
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
        kind = find_kind.search(nfc(i["path"].stem))
        i["kind"] = kind and (kind[1] if kind.groups() else kind[0]) or "?"
        frame = FRAME.match(i["path"].stem)
        i["scene"] = str(i["path"].parent), frame[1] if frame else i["path"].stem
        i["frame"] = int(frame[2]) if frame else 0
        skins[find_skin(i["path"])].append(i)
    print(f"# {root}\n이미지 {len(images)}장" + f", 열 수 없는 파일 {len(found) - len(images)}개" * (len(found) > len(images)))
    lost = skins.pop(None, [])
    if lost or not images:
        print(f"✗ 스킨(--group)을 알 수 없는 이미지 {len(lost)}장:")
        print("\n".join(f"  {i['path'].relative_to(root)}" for i in lost[:10]))
        if a.group.endswith(".json"):
            print("  목록을 다른 경로에서 만들었다면 이 폴더로 목록을 다시 만들거나 --group을 빼고 파일 이름으로 나누세요")
        return 2
    if target and any(target.is_relative_to(f) for f in {i["path"].parent.resolve() for i in images}):
        p.error("--link: give a new folder outside the images")
    if "/" not in a.group and not a.group.endswith(".json"):
        split = [title(name) for name, n in Counter(name for _, name in skins).items() if n > 1]
        if split:
            print(f"⚠ 여러 폴더에 나뉜 스킨 {len(split)}개는 폴더마다 따로 뽑습니다: {', '.join(split[:8])}. "
                  "합치려면 '/'가 든 규칙을 쓰거나 --group을 빼세요")
    held = sorted(map(len, skins.values()))
    fixed, matched = {}, Counter()  # Skins with a number of their own.
    for key, group in skins.items():
        for rule, n in special:
            if any(rule.search(nfc(i["path"].relative_to(root))) for i in group):
                fixed[key] = n
                matched[rule.pattern] += 1
                break
    print(f"스킨 {len(skins)}개, 스킨당 {held[0]}~{held[-1]}장 (가운데 {held[len(held) // 2]})")
    for line in censored({title(k): [i["path"] for i in g] for k, g in skins.items()}):
        print(line)

    parts, names_of = {}, {}
    for key, group in skins.items():
        scenes = defaultdict(list)
        for i in sorted(group, key=lambda i: (i["scene"], i["frame"], str(i["path"]))):
            scenes[i["scene"]].append(i)
        parts[key], names_of[key] = list(scenes.values()), {i["scene"] for i in group}
    for rule, n in special:
        print(f"{'  ' if matched[rule.pattern] else '⚠ '}{rule.pattern!r}가 있는 스킨 {matched[rule.pattern]}개는 {n}장씩")
    lengths = Counter(i["scene"] for i in images)
    some = sorted(map(len, names_of.values()))
    print(f"장면 {len(lengths)}개, 스킨당 {some[0]}~{some[-1]}개 (가운데 {some[len(some) // 2]}). 예: "
          + ", ".join(f"{name} {n}장" for (_, name), n in lengths.most_common(3)))
    if sum(n == 1 for n in lengths.values()) > len(images) / 2:
        print("⚠ 이미지 대부분이 1장짜리 장면입니다. 파일 이름 끝이 프레임 번호가 아니면 장면을 나눌 수 없어 그냥 무작위로 뽑는 것과 같습니다")

    def sampled(count):
        return {key: draw(p, fixed.get(key, count), share, large, top, random.Random(f"{a.seed} {title(key)}")) for key, p in parts.items()}

    def trained(key, some, count):
        """[(image, how often it is trained in an epoch)]"""
        goal = fixed.get(key, count) if a.repeat_short else 0
        return list(zip(some, times(some, goal, random.Random(f"{a.seed} repeat {title(key)}"))))

    def tally(some):
        return ", ".join(f"{k} {n}" for k, n in sorted(Counter(i["kind"] for i in some).items())[:8])

    print("\n## 스킨당 장수별 결과\n  스킨당 | 1에포크 스텝 | 뽑는 장수 | 장수가 모자란 스킨 | 모자란 장수 | 빠진 장면이 있는 스킨 | 종류별 장수")
    for n in sorted({*COUNTS, *([a.count] if a.count else [])}):
        short = [fixed.get(key, n) - len(group) for key, group in skins.items() if len(group) < fixed.get(key, n)]
        out = sampled(n)
        steps = sum(k for key, some in out.items() for _, k in trained(key, some, n))
        absent = sum(len({i["scene"] for i in out[key]}) < len(names_of[key]) for key in skins)
        everyone = [i for group in out.values() for i in group]
        print(f"{'▶' if n == a.count else ' '} {n} | {steps} | {len(everyone)} | {len(short)} | {sum(short)} | {absent} | {tally(everyone)}")
    if a.count is None:
        print(f"장수를 정하면: python sample.py {shlex.quote(str(root))} " + f"--group {shlex.quote(a.group)} " * (a.group != NAMES)
              + "".join(f"--count-with {shlex.quote(x)} " for x in a.count_with) + "--repeat-short " * a.repeat_short + "--count <장수>")
        return 0

    drawn = sampled(a.count)
    often = {key: trained(key, some, a.count) for key, some in drawn.items()}
    lines, few, gone = ["스킨\t전체\t뽑음\t모자람\t스텝\t최고 해상도용 큰 그림\t장면\t종류별 뽑음/전체"], [], []
    for key, group in skins.items():
        some, steps = drawn[key], sum(k for _, k in often[key])
        need = math.ceil(steps * share)
        big, had, kinds = sum(k for i, k in often[key] if area(i) > large), Counter(i["kind"] for i in group), Counter(i["kind"] for i in some)
        few += [title(key)] * (big < need)
        gone += [title(key)] * (len({i["scene"] for i in some}) < len(names_of[key]))
        lines.append("\t".join([title(key), str(len(group)), str(len(some)), str(fixed.get(key, a.count) - len(some)), str(steps), f"{min(big, need)}/{need}",
                                f"{len({i['scene'] for i in some})}/{len(names_of[key])}",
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

    if a.repeat_short:
        most = Counter({title(key): max(k for _, k in some) for key, some in often.items()})
        again = [(name, k) for name, k in most.most_common() if k > 1]
        print(f"반복해서 채운 스킨 {len(again)}개, 늘어난 스텝 {sum(k - 1 for some in often.values() for _, k in some)}. 1에포크 스텝 "
              f"{sum(k for some in often.values() for _, k in some)}")
        if again and again[0][1] >= MANY:
            print(f"⚠ 같은 그림을 {MANY}번 이상 반복하는 스킨 {sum(k >= MANY for _, k in again)}개. 구도와 포즈까지 외울 수 있습니다: "
                  + names([f"{name} {k}번" for name, k in again if k >= MANY]))
    if gone:
        print(f"⚠ 한 장도 안 뽑힌 장면이 있는 스킨 {len(gone)}개: {names(gone)}")
    if few:
        print(f"⚠ {sizes[-2][0]}²보다 큰 그림이 모자란 스킨 {len(few)}개. 모자란 만큼은 {sizes[-1][0]}² 차례에도 {sizes[-2][0]}²와 똑같이 학습됩니다: {names(few)}")
    print(f"스킨별 표: {runs / 'samples.tsv'}\n뽑은 목록: {runs / 'samples.json'}")
    if target:
        for k in sorted({k for some in often.values() for _, k in some}):
            link(root, [i for some in often.values() for i, n in some if n == k], target / f"repeat_x{k}" if k > 1 else target)
        print(f"링크 폴더: {target}. 원본은 그대로입니다. 캐시가 이 폴더에 쌓입니다. 다음은 survey.py --names --save-groups입니다")
    return 0


if __name__ == "__main__":
    sys.exit(main())
