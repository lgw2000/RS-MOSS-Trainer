"""Look through an image folder: its layout, sizes, captions, and how the images group into skins.

Only reads, unless --write creates the dataset config from what was found.
"""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from difflib import get_close_matches
import json
import math
import os
from pathlib import Path
import re
import shlex
from statistics import median, pvariance
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageOps

from rs_moss.schedule import NAMES, censored, grouping
from tune import ROOT, SUFFIXES, compare_orders, options as tune_options

Image.MAX_IMAGE_PIXELS = None  # Pillow refuses pictures above 179 megapixels. Originals can be 15,000 pixels wide.

SKIP = {"__MACOSX", "@eaDir", "__pycache__"}
SEP, TOKEN = r"[-_. ]+", r"[^-_. /]+"
CAPTIONS = (".txt", ".caption", ".json")
# "nin8, alice, 3, standing, ..." or the same without commas. The outfit has a number.
LABELS = (r"^\s*(?P<artist>[^,\n]+),\s*(?P<character>[^,\n]+),\s*(?P<outfit>[^,\n]*\d[^,\n]*)",
          r"^\s*(?P<artist>[^\s,]+)\s+(?P<character>[^\s,]+)\s+(?P<outfit>[^\s,]*\d[^\s,]*)")
REPEAT = re.compile(r"repeat_x([1-9]\d*)")


def walk(root):
    files = []
    for folder, below, names in os.walk(root, followlinks=True):
        here = Path(folder).resolve()
        below[:] = sorted(d for d in below if not d.startswith(".") and d not in SKIP
                          and Path(folder, d).resolve() not in (here, *here.parents))  # A link back up never ends.
        files += [Path(folder, n) for n in sorted(names) if not n.startswith(".")]
    return files


def probe(path):
    try:
        with Image.open(path) as image:
            return dict(path=path, size=image.size, alpha="A" in image.getbands() or "transparency" in image.info,
                        bytes=path.stat().st_size)
    except (OSError, ValueError, Image.DecompressionBombError) as exc:
        return dict(path=path, error=str(exc)[:80])


def patterns(root, images):
    """Ways the skins could be told apart: (description, regex or None)."""
    depth = max(len(i["path"].relative_to(root).parts) for i in images) - 1
    base = "^" + re.escape(root.as_posix())
    out, kinds = [], [re.escape(w) for w, *_, kind in words(root, images) if kind]
    if kinds:
        either = "|".join(kinds)
        out.append(("이름에서 종류 단어 앞까지", f"(?i)^(.+?)[-_. ]*(?:{either})"))
        if len({i["path"].parent for i in images}) > 1:
            out.append(("이름에서 종류 단어 앞까지 (폴더 무시)", f"(?i)/([^/]+?)[-_. ]*(?:{either})[^/]*$"))
    out += [("이름에서 끝 번호를 뗀 것", r"^(.+?)[-_. (]*\d*\)?$")]
    out += [(f"폴더 {k}단계", f"{base}/([^/]+(?:/[^/]+){{{k - 1}}})/") for k in range(1, depth + 1)]
    folders = len({i["path"].parent for i in images}) > 1
    for k in range(1, 4):
        lead, tail = f"({TOKEN}(?:{SEP}{TOKEN}){{{k - 1}}}){SEP}", f"(?:{SEP}{TOKEN}){{{k}}}"
        out += [(f"이름 앞 {k}마디", f"^{lead}"), (f"이름에서 뒤 {k}마디를 뗀 것", f"^(.+){tail}$")]
        if folders:
            out += [(f"이름 앞 {k}마디 (폴더 무시)", f"/{lead}[^/]*$"),
                    (f"이름에서 뒤 {k}마디를 뗀 것 (폴더 무시)", rf"/([^/]+){tail}\.[^./]+$")]
    if folders:
        out.append(("이름이 같은 것끼리 (폴더 무시)", r"/([^/]+)\.[^./]+$"))
    return out


def group(images, pattern):
    find = grouping(pattern)
    groups, lost = defaultdict(list), []
    for i in images:
        key = find(i["path"])
        (lost if key is None else groups[key]).append(i)
    return groups, lost


def area(i):
    return math.prod(i["size"])


def rate(images, pattern):
    groups, lost = group(images, pattern)
    counts = sorted(map(len, groups.values())) or [0]
    # A skin holds images of different sizes, and maybe many frames of each.
    good = sum(len(g) for g in groups.values() if len({area(i) for i in g}) > 1)
    return dict(groups=len(groups), smallest=counts[0], middle=median(counts), largest=counts[-1], lost=len(lost),
                fit=good / len(images), key=frozenset(frozenset(i["path"] for i in g) for g in groups.values()))


def candidates(root, images):
    seen, rows = set(), []
    for name, pattern in patterns(root, images):
        row = rate(images, pattern) | dict(name=name, pattern=pattern)
        if row["groups"] > 1 and row["key"] not in seen:
            seen.add(row["key"])
            rows.append(row)
    return sorted(rows, key=lambda r: (-round(r["fit"], 2), r["lost"], -r["groups"]))


def words(root, images):
    """Words found in many paths: (word, images, usual size, whether it looks like a kind of picture).

    Pictures of one kind have similar sizes. A skin's name appears on all sizes.
    """
    found = defaultdict(list)
    for i in images:
        text = i["path"].relative_to(root).with_suffix("").as_posix()
        for word in {w.lower() for w in re.split(r"[-_. /()\[\]\d]+", text) if len(w) > 1}:
            found[word].append(area(i))
    def spread(areas):
        return pvariance(math.log(a) for a in areas)

    usual = spread(area(i) for i in images)
    rows = [(w, len(a), median(a) / 1e6, spread(a) < 0.4 * usual) for w, a in found.items()
            if len(a) >= max(2, 0.03 * len(images))]
    return sorted(rows, key=lambda r: -r[1])[:15]


def title(key):
    if isinstance(key, tuple):
        return " / ".join(title(k) for k in key)
    return Path(key).name if key.startswith("/") else key


def spread_out(group, limit):
    """A few images from the largest to the smallest, so that many frames of one scene do not fill the list."""
    group = sorted(group, key=lambda i: (-area(i), str(i["path"])))
    if len(group) <= limit:
        return group
    return [group[round(k * (len(group) - 1) / (limit - 1))] for k in range(limit)]


def show_group(root, key, group, limit=10):
    lines = [f"  [{title(key)}] {len(group)}장"]
    for i in spread_out(group, limit):
        lines.append(f"    {i['size'][0]}x{i['size'][1]}  {i['path'].relative_to(root)}")
    return lines + [f"    … {len(group) - limit}장 더"] * (len(group) > limit)


def sheet(root, groups, path, rows=6, columns=8, side=240, choose=spread_out):
    """Small pictures of a few groups, largest original first, to check the grouping by eye."""
    keys = sorted(groups, key=str)
    keys = [keys[(2 * k + 1) * len(keys) // (2 * min(rows, len(keys)))] for k in range(min(rows, len(keys)))]
    page = Image.new("RGB", (columns * side, len(keys) * (side + 16)), "white")
    pen = ImageDraw.Draw(page)

    def small(i):
        with Image.open(i["path"]) as image:
            image.draft("RGB", (side, side))
            image.thumbnail((side - 6, side - 6))
            return ImageOps.pad(image.convert("RGBA"), (side - 6, side - 6), color=(128, 128, 128, 255))

    with ThreadPoolExecutor(4) as pool:
        for row, key in enumerate(keys):
            picked = choose(groups[key], columns)
            for column, (i, image) in enumerate(zip(picked, pool.map(small, picked))):
                x, y = column * side, row * (side + 16)
                page.paste(image, (x, y + 14), image)
                pen.text((x + 2, y), f"{row + 1}-{column + 1}  {i['size'][0]}x{i['size'][1]}", fill="black")
    page.save(path, quality=88)
    return keys


def repeats(path):
    """sample.py --repeat-short links the images to train n times into a folder named repeat_x<n>."""
    return next((int(m[1]) for m in map(REPEAT.fullmatch, reversed(Path(path).parts)) if m), 1)


def config(images, extension):
    lines = ["# Written by survey.py", "[general]", f'caption_extension = "{extension}"', "shuffle_caption = false",
             "enable_bucket = true", "bucket_no_upscale = true", "bucket_reso_steps = 16", "", "[[datasets]]", "batch_size = 1"]
    for folder in sorted({i["path"].parent for i in images}):  # sd-scripts does not look into subfolders.
        lines += ["", "[[datasets.subsets]]", f"image_dir = {json.dumps(str(folder), ensure_ascii=False)}", f"num_repeats = {repeats(folder)}"]
    return "\n".join(lines) + "\n"


def plain(text):
    """One spelling for names that only differ in case, spaces or leading zeros."""
    return re.sub(r"\d+", lambda m: str(int(m[0])), re.sub(r"[\s_-]+", " ", text).strip().casefold())


def read_labels(images, extension, rule):
    """Artist, character and outfit from the start of each caption. Returns (rule used, images without them)."""
    texts = {}
    for i in images:
        path = i["path"].with_suffix(extension)
        texts[i["path"]] = path.read_text(encoding="utf-8-sig", errors="replace") if path.is_file() else ""
    rules = [re.compile(r) for r in ([rule] if rule else LABELS)]
    best = max(rules, key=lambda r: sum(bool(r.search(t)) for t in texts.values()))
    for i in images:
        match = best.search(texts[i["path"]])
        i["label"] = {k: v.strip() for k, v in match.groupdict().items()} if match else None
        i["rest"] = texts[i["path"]][match.end():].strip(" ,\n") if match else ""
    return best.pattern, [i for i in images if i["label"] is None]


def report_labels(root, images):
    named = [i for i in images if i["label"]]

    def show(text, items):
        if items:
            print(f"⚠ {text}: {len(items)}건. " + "; ".join(items[:8]) + " …" * (len(items) > 8))

    count = {k: Counter(plain(i["label"][k]) for i in named) for k in ("artist", "character", "outfit")}
    skins, by, spelled = defaultdict(list), defaultdict(set), defaultdict(Counter)
    for i in named:
        artist, who, outfit = (plain(i["label"][k]) for k in ("artist", "character", "outfit"))
        skins[who, outfit].append(i)
        by[who].add(artist)
        by[who, outfit].add(artist)
        for k, v in i["label"].items():
            spelled[k, plain(v)][v] += 1
    sizes = sorted(map(len, skins.values()))
    print(f"작가 {len(count['artist'])}명, 캐릭터 {len(count['character'])}명, 의상(캐릭터+번호) {len(skins)}벌, "
          f"의상당 {sizes[0]}~{sizes[-1]}장 (가운데 {median(sizes):g}), 4장 미만인 의상 {sum(n < 4 for n in sizes)}벌")
    print("  작가별 장수: " + ", ".join(f"{a} {n}" for a, n in count["artist"].most_common(12)) + " …" * (len(count["artist"]) > 12))
    shared = [w for w in count["character"] if len(by[w]) > 1]
    print(f"  여러 작가가 그린 캐릭터: {len(shared)}명" + (f" 예) {', '.join(shared[:5])}" if shared else ""))
    show("표기가 섞인 이름", [" / ".join(f"{v} {n}장" for v, n in c.most_common()) for c in spelled.values() if len(c) > 1])
    close = []
    for kind in ("artist", "character"):
        names = sorted(count[kind])
        for k, name in enumerate(names[:3000]):
            # Artist names such as nin8 and nin9 may both be right, so numbers must agree.
            digits = re.sub(r"\D", "", name)
            close += [f"{name} {count[kind][name]}장 / {x} {count[kind][x]}장"
                      for x in get_close_matches(name, names[k + 1:], n=2, cutoff=0.85) if re.sub(r"\D", "", x) == digits]
    show("오타로 의심되는 비슷한 이름", close)
    show("작가와 캐릭터에 같은 이름", sorted(set(count["artist"]) & set(count["character"])))
    show("한 의상에 작가가 둘 이상 (번호가 겹쳤는지 확인)", [f"{w} {o}: {', '.join(sorted(by[w, o]))}" for w, o in skins if len(by[w, o]) > 1])
    wearers = defaultdict(set)
    for who, outfit in skins:
        wearers[outfit].add(who)
    reused = [f"{o}: {', '.join(sorted(w)[:4])}" + " …" * (len(w) > 4) for o, w in sorted(wearers.items()) if len(w) > 1]
    if reused:
        show("같은 의상 번호를 쓰는 캐릭터가 여럿 (번호만으로는 의상이 구분되지 않음)", reused)
    else:
        print("  의상 번호는 캐릭터끼리 겹치지 않음")
    show("이름 뒤에 설명이 없음", [str(i["path"].relative_to(root)) for i in named if not i["rest"]])

    def inside(i):
        return plain(i["label"]["character"]).replace(" ", "") in plain(i["path"].relative_to(root).as_posix()).replace(" ", "")

    odd = [i for i in named if not inside(i)]
    if len(odd) < 0.5 * len(named):  # Otherwise the files are simply named differently.
        show("파일 경로에 캡션의 캐릭터 이름이 없음 (잘못 붙은 캡션인지 확인)",
             [f"{i['path'].relative_to(root)} → {i['label']['character']}" for i in odd])
    return skins


def report_whole(root, folder, images, extension, artists):
    """A folder without outfit numbers. Returns the images without a caption."""
    texts = {}
    for i in images:
        path = i["path"].with_suffix(extension)
        texts[i["path"]] = path.read_text(encoding="utf-8-sig", errors="replace").strip() if path.is_file() else ""
    empty = [p for p, t in texts.items() if not t]
    print(f"\n## {folder}: 의상 번호 없이 통째로 한 묶음, {len(images)}장")
    for place in range(2):
        parts = Counter(x[place].strip()[:40] for x in (t.split(",") for t in texts.values() if t) if len(x) > place)
        print(f"  캡션의 {place + 1}번째 단어: " + ", ".join(f"{w!r} {n}장" for w, n in parts.most_common(5)) + " …" * (len(parts) > 5))
    if empty:
        print(f"✗ 캡션이 없거나 빈 이미지 {len(empty)}장: " + ", ".join(str(p.relative_to(root)) for p in empty[:8]))
    for artist in sorted(artists):
        found = [p for p, t in texts.items() if artist in {plain(x) for x in t.split(",")}]
        if found:
            print(f"⚠ 다른 데이터의 작가 이름 {artist!r}이 들어 있음: {len(found)}장 예) {found[0].relative_to(root)}. 화풍이 섞입니다")
    return empty


FRAME = re.compile(r"^(.*?)[-_. (]*(\d+)\)?$")
# Judged on imitations of an animation: swaying and compression stay below the first level, a blush is above it,
# closed eyes or an open mouth above the second, a moved hand or a new pose above the third.
LEVELS = (0.012, 0.04, 0.15)
SIDE, TILE = 512, 8


def sequences(images):
    """Images whose names differ only in the last number, in order."""
    out = defaultdict(list)
    for i in images:
        match = FRAME.match(i["path"].stem)
        if match and match[1]:
            out[i["path"].parent, match[1]].append((int(match[2]), str(i["path"]), i))
    return {k: [i for *_, i in sorted(v, key=lambda x: x[:2])] for k, v in out.items() if len(v) > 1}


def thumb(i, side=SIDE):
    """The picture on grey as [itself, darkest nearby, brightest nearby], each side x side x 3."""
    with Image.open(i["path"]) as image:
        image.draft("RGB", (side, side))
        image = image.convert("RGBA").resize((side, side), Image.Resampling.BOX, reducing_gap=2)
    flat = Image.new("RGBA", image.size, (128, 128, 128, 255))
    flat.alpha_composite(image)
    picture = np.asarray(flat.convert("RGB"))

    def nearby(best):
        found = picture
        for ways in ((2, 0), (0, 2)):  # Down and up, then sideways.
            wide = np.pad(found, [(w, w) for w in ways] + [(0, 0)], mode="edge")
            found = best.reduce([wide[k if ways[0] else slice(None), k if ways[1] else slice(None)]
                                 for k in (slice(n, n + side) for n in range(5))])
        return found

    return np.stack([picture, nearby(np.minimum), nearby(np.maximum)])


def gap(one, many):
    """The largest change in any small tile, from 0 to 1, between one picture and each of the others.

    A colour that the other picture has within two pixels does not count. That hides small movement of
    the whole figure, but not closed eyes, which hardly change the average over the picture.
    """
    def beyond(picture, low, high):
        return np.maximum(np.maximum(picture, high) - high, low - np.minimum(picture, low))

    change = np.maximum(beyond(one[0], many[:, 1], many[:, 2]), beyond(many[:, 0], one[1], one[2]))
    n = len(many), SIDE // TILE, TILE, SIDE // TILE, TILE * 3
    return change.reshape(n).sum(axis=4, dtype=np.uint16).sum(axis=2, dtype=np.uint32).max(axis=(1, 2)) / (TILE * TILE * 3 * 255)


def novelty(pictures, pool):
    """How much each picture differs from those taken before it. The most different one is taken each time.

    The first picture gets 1. Pictures that hardly differ from a taken one are never taken and keep that
    small difference. The pictures taken down to any level differ at least that much from each other.
    """
    near, score, left, k = np.ones(len(pictures)), np.zeros(len(pictures)), np.arange(len(pictures)), 0
    while True:
        score[k], left = near[k], left[left != k]
        parts = [left[n:n + 16] for n in range(0, len(left), 16)]
        for part, found in zip(parts, pool.map(lambda part: gap(pictures[k], pictures[part]), parts)):
            near[part] = np.minimum(near[part], found)
        same = near[left] < LEVELS[0]
        score[left[same]], left = near[left[same]], left[~same]
        if not len(left):
            return score
        k = left[near[left].argmax()]


def report_frames(root, images, path):
    runs = sequences(images)
    if not runs:
        print("이름 끝의 번호만 다른 그림이 없습니다")
        return
    lengths = sorted(map(len, runs.values()))
    inside = sum(lengths)
    print(f"이어지는 그림 {len(runs)}묶음, {inside}장 (묶음당 {lengths[0]}~{lengths[-1]}장, 가운데 {median(lengths):g}). 나머지 {len(images) - inside}장은 낱장")
    kept = {level: 0 for level in LEVELS}
    rows, longest = [], sorted(runs, key=lambda k: -len(runs[k]))
    with ThreadPoolExecutor(8) as pool:
        for key in longest:
            pictures = np.stack(list(pool.map(thumb, runs[key])))
            scores = novelty(pictures, pool)
            chosen = {level: np.flatnonzero(scores >= level) for level in LEVELS}
            for level in LEVELS:
                kept[level] += len(chosen[level])
            if len(rows) < 8:
                name = (key[0] / key[1]).relative_to(root)
                rows.append(f"  {name}: {len(pictures)}장 → " + ", ".join(str(len(chosen[x])) for x in LEVELS))
                strip(pictures, chosen, path, len(rows))
    total = len(images)
    for level, text in zip(LEVELS, ("거의 똑같은 것만 뺌", "홍조처럼 옅은 변화까지 뺌", "표정 변화까지 빼고 큰 차이만 남김")):
        n = total - inside + kept[level]
        print(f"  {text} (기준 {level:.1%}): 전체 {total}장 중 {n}장이 서로 다름 ({n / total:.0%})")
    print("긴 묶음부터 (기준 " + ", ".join(f"{x:.1%}" for x in LEVELS) + "에서 남는 장수):\n" + "\n".join(rows))
    print(f"미리보기: {path} (긴 묶음 8개에서 고르게 뽑은 16장. 초록 점은 순서대로 위 세 기준에서 남는 그림)")


def strip(pictures, chosen, path, row, columns=16, side=96):
    page = Image.open(path).convert("RGB") if row > 1 else Image.new("RGB", (columns * side, 8 * (side + 10)), "white")
    pen = ImageDraw.Draw(page)
    count = min(columns, len(pictures))
    for column in range(count):
        k, y = column * len(pictures) // count, (row - 1) * (side + 10)
        page.paste(Image.fromarray(pictures[k, 0]).resize((side, side)), (column * side, y + 10))
        for dot, level in enumerate(LEVELS):
            pen.ellipse((column * side + 10 * dot + 2, y + 2, column * side + 10 * dot + 8, y + 8),
                        fill="green" if k in chosen[level] else "lightgray")
    page.save(path)


def save_groups(p, path, table):
    if path.suffix != ".json" or path.exists():
        p.error("--save-groups: 새 .json 파일 이름을 주세요")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(dict(sorted(table.items())), indent=0, ensure_ascii=False))
    print(f"묶음 목록: {path} ({sum(v is None for v in table.values())}장은 null). null이나 예외를 고친 뒤 --group {path}")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("path", type=Path, help="Folder with the images, in any layout")
    p.add_argument("--group", metavar="RULE", help="Try this --schedule-group and show the skins it finds")
    p.add_argument("--names", action="store_true",
                   help="Tell skins apart by file names alone, like alice_01_cutscene_0001. Short for --group with that rule")
    p.add_argument("--save-groups", type=Path, metavar="FILE",
                   help="With --group or --captions: list the group of every image in this .json file, to correct by hand")
    p.add_argument("--captions", nargs="?", const="", metavar="REGEX",
                   help="Read artist, character and outfit from the start of each caption, check them, and group by "
                        "artist, character and outfit. REGEX with those three named groups replaces the usual forms")
    p.add_argument("--whole", action="append", default=[], metavar="FOLDER",
                   help="With --names, --group or --captions: a folder inside PATH without outfit numbers. All of it is one group. "
                        "May be repeated")
    p.add_argument("--frames", action="store_true", help="Measure how many numbered frames look almost the same. Opens every image")
    p.add_argument("--schedule", default="2560:75%,3072:25%", help="Schedule for the comparison")
    p.add_argument("--write", action="store_true", help="Create $MOSS_RUNS/custom.toml with every folder found")
    a = p.parse_args(argv)
    root = Path(os.path.abspath(a.path.expanduser()))
    root = root.parent.resolve() / root.name  # Also for a linked folder the same paths as from its parent folder.
    if not root.is_dir():
        p.error(f"폴더가 없습니다: {root}")
    try:
        grouping(a.group)
        if a.captions and set(re.compile(a.captions).groupindex) != {"artist", "character", "outfit"}:
            raise ValueError("--captions needs the named groups artist, character and outfit")
    except (OSError, ValueError, re.error) as exc:
        p.error(str(exc))
    if a.names and a.group:
        p.error("--names and --group are both rules, give one")
    a.group = NAMES if a.names else a.group
    if a.whole and a.captions is None and not a.group:
        p.error("--whole goes with --names, --group or --captions")
    if a.captions is not None and a.group:
        p.error("--captions and --group are separate steps")
    runs = Path(os.environ.get("MOSS_RUNS", ROOT / "runs")).resolve()

    files = walk(root)
    with ThreadPoolExecutor(8) as pool:
        found = list(pool.map(probe, (f for f in files if f.suffix.lower() in SUFFIXES)))
    images, broken = [i for i in found if "size" in i], [i for i in found if "error" in i]
    if not images:
        print(f"✗ 이미지를 찾지 못했습니다: {root}")
        return 2
    others = Counter(f.suffix.lower() or "(없음)" for f in files if f.suffix.lower() not in SUFFIXES)
    extension = max(CAPTIONS, key=lambda e: sum(i["path"].with_suffix(e).is_file() for i in images))
    bare = [i for i in images if not i["path"].with_suffix(extension).is_file()]
    folders = defaultdict(list)
    for i in images:
        folders[i["path"].parent].append(i)
    alike = Counter((i["bytes"], i["size"]) for i in images)
    twins = sum(n - 1 for n in alike.values())
    names = Counter((i["path"].parent, i["path"].stem) for i in images)

    print(f"# {root}\n이미지 {len(images)}장, 폴더 {len(folders)}개, 다른 파일 {dict(others.most_common(6))}")
    print(f"캡션 {extension}: {len(images) - len(bare)}장 있음, {len(bare)}장 없음" + (f" 예) {bare[0]['path'].relative_to(root)}" if bare else ""))
    for text, n in (("열 수 없음", len(broken)), ("투명도 있음", sum(i["alpha"] for i in images)),
                    ("용량과 크기가 같아 중복으로 의심됨", twins), ("한 폴더에 이름이 같고 확장자만 다름", sum(n - 1 for n in names.values()))):
        if n:
            print(f"⚠ {text}: {n}장")
    areas = sorted(map(area, images))
    print("크기(백만 화소): " + ", ".join(f"{q}% {areas[min(len(areas) - 1, len(areas) * q // 100)] / 1e6:.1f}" for q in (0, 25, 50, 75, 100))
          + "  (2560²=6.6, 3072²=9.4)")
    print("\n## 폴더 (장수, 가운데 크기)")
    for folder in sorted(folders)[:15]:
        print(f"  {folder.relative_to(root)}/  {len(folders[folder])}장, {median(map(area, folders[folder])) / 1e6:.1f}")
    if len(folders) > 15:
        print(f"  … {len(folders) - 15}개 더")
    print("\n## 자주 나오는 단어 (장수, 가운데 크기). *는 크기가 일정해서 그림 종류로 보이는 단어")
    print("  " + ", ".join(f"{w}{'*' * kind} {n}장 {m:.1f}" for w, n, m, kind in words(root, images)))

    if a.frames:
        runs.mkdir(parents=True, exist_ok=True)
        print("\n## 비슷한 프레임. 이미지는 그대로 둡니다")
        report_frames(root, images, runs / "frames.png")
        return 0

    everything, whole = images, {}
    for folder in a.whole:
        whole[folder] = [i for i in images if Path(os.path.normpath(root / folder)) in i["path"].parents]
        if not whole[folder]:
            p.error(f"--whole: no images in {root / folder}")
    apart = {str(i["path"]): f"whole {folder}" for folder, items in whole.items() for i in items}
    if len(apart) < sum(map(len, whole.values())):
        p.error("--whole: folders overlap")
    images = [i for i in images if str(i["path"]) not in apart]
    if not images:
        p.error("--whole: covers every image")

    if a.captions is not None:
        rule, missing = read_labels(images, extension, a.captions)
        print(f"\n## 캡션의 작가, 캐릭터, 의상. 읽은 형식: {rule}")
        if missing:
            print(f"✗ 형식에 맞지 않는 캡션 {len(missing)}장:")
            for i in missing[:10]:
                path = i["path"].with_suffix(extension)
                text = path.read_text(encoding="utf-8-sig", errors="replace")[:80] if path.is_file() else "(캡션 없음)"
                print(f"  {i['path'].relative_to(root)}: {text!r}")
        if len(missing) == len(images):
            return 2
        skins = report_labels(root, images)
        artists = {plain(i["label"]["artist"]) for i in images if i["label"]}
        empty = [x for folder, items in whole.items() for x in report_whole(root, folder, items, extension, artists)]
        if a.save_groups:
            # The artist is part of the group: fan art must not compete with the originals for the high resolution.
            table = {str(i["path"]): " ".join(plain(i["label"][k]) for k in ("artist", "character", "outfit"))
                     for g in skins.values() for i in g}
            save_groups(p, a.save_groups, table | apart | {str(i["path"]): None for i in missing})
        return 2 if missing or empty else 0

    if a.group is None:
        print("\n## 스킨 묶음 후보. 이름을 보고 고르세요. 점수는 '크기가 다른 그림이 2장 이상 모인 묶음'에 든 이미지 비율일 뿐입니다")
        rows = candidates(root, images)[:8]
        for number, r in enumerate(rows, 1):
            print(f"{number}. {r['name']}: {r['groups']}묶음, 묶음당 {r['smallest']}~{r['largest']}장 (가운데 {r['middle']:g}), 점수 {r['fit']:.0%}"
                  + f", 해당 없음 {r['lost']}장" * bool(r["lost"]) + f"\n   --group {shlex.quote(r['pattern'])}")
            groups, _ = group(images, r["pattern"])
            keys = sorted(groups, key=str)
            print("\n".join(show_group(root, keys[len(keys) // 2], groups[keys[len(keys) // 2]], 5)))
        if not rows:
            print("  찾지 못했습니다. 이름 규칙을 보고 정규식을 직접 만드세요")
        return 0

    groups, lost = group(images, a.group)
    counts = Counter(map(len, groups.values()))
    print(f"\n## 고른 묶음: {len(groups)}개. 장수별 묶음 수: " + ", ".join(f"{n}장 {c}개" for n, c in sorted(counts.items())[:20]))
    for line in censored({title(k): [i["path"] for i in g] for k, g in groups.items()}):
        print(line)
    if a.save_groups:
        table = {str(i["path"]): title(key) if a.group.endswith(".json") or "/" in a.group else str(i["path"].parent.relative_to(root) / title(key[1]))
                 for key, g in groups.items() for i in g} | apart | {str(i["path"]): None for i in lost}
        save_groups(p, a.save_groups, table)
    if lost:
        print(f"✗ 어느 묶음에도 들지 않는 이미지 {len(lost)}장. 규칙을 고치거나, --save-groups로 목록을 만들어 직접 지정하세요:")
        print("\n".join(f"  {i['path'].relative_to(root)}" for i in lost[:10]))
        return 2
    for folder, items in whole.items():
        print(f"  {folder}: 통째로 한 묶음, {len(items)}장")
        groups[f"whole {folder}"] = items
    runs.mkdir(parents=True, exist_ok=True)
    picture = runs / "survey.jpg"
    for number, key in enumerate(sheet(root, groups, picture), 1):
        print(f"{number}행" + "\n".join(show_group(root, key, groups[key])))
    print(f"미리보기: {picture} (한 줄이 한 묶음, 왼쪽부터 큰 원본)")
    alone = sum(len(g) == 1 for g in groups.values())
    if alone:
        print(f"⚠ 1장뿐인 묶음 {alone}개. 이름이 조금 달라 떨어져 나온 것인지 확인하세요: "
              + ", ".join(title(k) for k, g in groups.items() if len(g) == 1)[:400])
    if a.save_groups:
        a.group = str(a.save_groups.resolve())
    elif whole:
        print("--whole을 학습에 쓰려면 --save-groups <새 파일>로 목록을 만드세요")
        return 0
    images = everything
    plan = tune_options(["--schedule", a.schedule, "--schedule-by", "size", "--schedule-group", a.group])
    print("\n## 3072²를 주는 방식 비교\n" + "\n".join(
        x.replace("▶", " ") for x in compare_orders(plan, [i | dict(repeats=repeats(i["path"].parent)) for i in images])))
    if a.write:
        path = runs / "custom.toml"
        text = config(images, extension)
        if path.is_file() and path.read_text() != text:
            print(f"✗ 이미 있는 설정이라 덮어쓰지 않았습니다: {path}")
            return 3
        path.write_text(text)
        print(f"\n데이터 설정을 썼습니다: {path}")
    print(f"tune.py에 넣을 값: --schedule-by size --schedule-group {shlex.quote(a.group)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
