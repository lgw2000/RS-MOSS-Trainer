"""--schedule: split every epoch into resolution phases, training each image once.

"2560:3,3072:1" trains the first 75% of each epoch at a 2560 x 2560 area and the last 25%
at 3072 x 3072. sd-scripts picks a bucket with the image's own aspect ratio at each size.
The images of a phase change every epoch: over four epochs, each one is trained three
times at 2560 and once at 3072.

--schedule-by size keeps the same mixture but gives the higher resolutions to the largest
originals of each group. A group is a folder, or what --schedule-group matches in the file
names of one folder. A pattern with a slash is matched against whole paths instead, across folders.
It can also be a .json file that lists the group of every path, for names without a clear rule.

--schedule-rounds N goes through the phases N times per epoch. Every round takes the same number of
images from each group, at every resolution as evenly as whole images allow. --lr-fall-rounds M then
lowers the learning rate between rounds, never inside one, so that no group is trained at a lower rate.

--even-noise also gives each item its place in the noise-level distribution (Plan.level, used by levels.py).
"""
from collections import Counter
import copy
from fractions import Fraction
import hashlib
from heapq import heapify, heappop, heapreplace
from itertools import accumulate, groupby
import json
import math
from pathlib import Path
import random
import re
import unicodedata

STEP = 16
GOLDEN = (5 ** 0.5 - 1) / 2
# alice_01_cutscene_0001.png belongs to alice_01, in whatever folder it is. alice_068001_c_... is the censored version of
# alice_068001, which wears something else, and so a skin of its own.
NAMES = r"/([^/]+?_(?:\d{6}_[cC](?=_)|\d+))_[^/]*$"
CENSORED = re.compile(r"(?:^|_|\D)\d{6}_[cC](?:_|$)")


def censored(skins):
    """Lines for the user about {name: [paths]}: how many skins are censored versions, and pictures that only look like one."""
    own = {k: paths for k, paths in skins.items() if CENSORED.search(k)}
    lines = [f"검열판(_c) 스킨 {len(own)}개, {sum(map(len, own.values()))}장. 원래 스킨과 따로 셉니다. 예: {', '.join(sorted(own)[:4])}"] if own else []
    odd = [p for k, paths in skins.items() if k not in own for p in paths if CENSORED.search(Path(p).stem)]
    if odd:
        lines.append(f"⚠ 이름 뒤쪽에만 _c가 있어 원래 스킨에 섞인 이미지 {len(odd)}장. 검열판이면 따로 묶어야 합니다. 예: {Path(odd[0]).name}")
    return lines


def parse(text):
    """[(pixels, weight)] in the order written. Shares may be 3:1, 75%:25% or 0.75:0.25."""
    sizes, shares, percent = [], [], 0
    for part in (x.strip() for x in text.split(",")):
        match = re.fullmatch(r"([0-9]+)(?::([0-9]+(?:\.[0-9]+)?)(%?))?", part)
        if match is None:
            raise ValueError(f"cannot read {part!r}, expected something like 2560:3 or 2560:75%")
        size, share = int(match[1]), Fraction(match[2] or "1")
        percent += bool(match[3])
        if size < 256 or size % STEP or share <= 0:
            raise ValueError(f"{part!r}: use a multiple of {STEP} from 256, and a share above 0")
        if size in sizes:
            raise ValueError(f"{size} is listed twice")
        sizes.append(size)
        shares.append(share)
    if percent and (percent != len(shares) or sum(shares) != 100):
        raise ValueError("give every resolution a percentage, adding up to 100%")
    scale = math.lcm(*(x.denominator for x in shares))
    weights = [int(x * scale) for x in shares]
    weights = [x // math.gcd(*weights) for x in weights]
    if sum(weights) > 1000:
        raise ValueError("use rounder shares, such as whole percentages")
    return list(zip(sizes, weights))


def halves(n):
    """0, 1/2, 1/4, 3/4, 1/8, ...: however many are taken, they are spread evenly between 0 and 1."""
    x, step = 0.0, 0.5
    while n:
        x, n, step = x + step * (n & 1), n >> 1, step / 2
    return x


def cycle(entries):
    """Entry numbers for one cycle, each spread out as evenly as its weight allows."""
    total = sum(weight for _, weight in entries)
    credit, slots = [0] * len(entries), []
    for _ in range(total):
        credit = [c + weight for c, (_, weight) in zip(credit, entries)]
        best = max(range(len(entries)), key=lambda i: credit[i])
        credit[best] -= total
        slots.append(best)
    return slots


def expand(spec, entries):
    """Copy each dataset block once per entry. Returns a config sd-scripts reads."""
    general, out = spec.get("general", {}), []
    for size, _ in entries:
        for source in spec["datasets"]:
            block = copy.deepcopy(source)
            if not block.get("enable_bucket", general.get("enable_bucket", False)):
                raise ValueError("--schedule needs enable_bucket = true")
            if any(subset.get("is_reg") for subset in block["subsets"]):
                raise ValueError("--schedule does not support regularization images")
            block["resolution"] = size
            block["max_bucket_reso"] = max(size, block.get("max_bucket_reso", general.get("max_bucket_reso", 0)))
            out.append(block)
    return {**copy.deepcopy(spec), "datasets": out}


def grouping(rule):
    """Function from a path to its group, or to None for no group.

    rule: None for folders, a regular expression, or a .json file with {path: group}.
    """
    if rule is None:
        return lambda path: str(Path(path).parent)
    if rule.endswith(".json"):
        table = json.loads(Path(rule).read_text())
        if not isinstance(table, dict) or not all(isinstance(x, str) for x in table.values()):
            raise ValueError(f"{rule}: expected {{path: group}}")
        return lambda path: table.get(str(path))
    try:
        pattern = re.compile(rule)
    except re.error as exc:
        raise ValueError(f"{rule!r}: {exc}")

    def find(path):
        # macOS may write Korean names as separate letters.
        path, whole = Path(unicodedata.normalize("NFC", str(path))), "/" in rule
        match = pattern.search(path.as_posix() if whole else path.stem)
        if match is None:
            return None
        key = match.groups() or match[0]
        return key if whole else (str(path.parent), key)

    return find


def listing(group):
    """What a resumed run knows --schedule-group by: a listing (.json) by its contents, so that it cannot use an edited
    one, and a rule by itself."""
    return hashlib.sha256(Path(group).read_bytes()).hexdigest()[:16] if (group or "").endswith(".json") else group


class Plan:
    def __init__(self, text, epochs, seed, by="turn", group=None, rounds=1):
        self.entries, self.rounds = parse(text), rounds
        self.slots = cycle(self.entries)
        self.epochs, self.seed = epochs, seed
        self.text = ",".join(f"{size}:{weight}" for size, weight in self.entries)
        self.by, self.find_group = by, grouping(group)
        if by == "size":
            self.text += f" by size in {listing(group) or 'folders'}"
        if rounds > 1:
            self.text += f" in {rounds} even rounds"
        self.tables, self.turns = {}, {}
        self.items = []
        self.found = self.shifts = None

    def __len__(self):
        return len(self.items)

    def _group(self, path):
        key = self.find_group(path)
        if key is None:
            raise ValueError(f"--schedule-group has no group for {str(path)!r}")
        return key

    def arrange(self, images):
        """Take {path: (repeats, (width, height))} and fix which slots of the cycle each item uses."""
        rng, paths = random.Random(self.seed), sorted(images)
        rng.shuffle(paths)
        groups = {}
        if self.by == "size":
            for path in paths:
                groups.setdefault(self._group(path), []).append(path)
            # Smallest first. The sort is stable, so equal sizes stay shuffled.
            paths = [p for g in groups.values() for p in sorted(g, key=lambda p: math.prod(images[p][1]))]
        self.items = [(path, k) for path in paths for k in range(images[path][0])]
        self.groups, start = [], 0
        for group in groups.values():
            stop = start + sum(images[p][0] for p in group)
            ties = [list(t) for _, t in groupby(range(start, stop), key=lambda i: math.prod(images[self.items[i][0]][1]))]
            self.groups.append((start, stop, ties))
            start = stop
        self.tables, self.turns, self.shifts = {}, {}, None

    def entry(self, epoch, item):
        if epoch not in self.tables:
            # Consecutive items differ, so repeats of an image spread over resolutions too.
            table = [self.slots[(i + epoch) % len(self.slots)] for i in range(len(self))]
            for start, stop, ties in self.groups:
                # Each group keeps its slots, in order of resolution. Equal sizes take turns.
                ordered = sorted(table[start:stop], key=lambda e: self.entries[e][0])
                for tie in ties:
                    part, ordered = ordered[:len(tie)], ordered[len(tie):]
                    # Move on by as many as got the best slots, so that the next epoch serves others.
                    step = epoch * (part.count(part[-1]) if part[0] != part[-1] else 0)
                    for k, e in enumerate(part):
                        table[tie[(k + step) % len(tie)]] = e
            self.tables[epoch] = table
        return self.tables[epoch][item]

    def level(self, epoch, item):
        """Where in the noise-level distribution this item is trained in this epoch: a share of it, from 0 to 1.

        Neighbours in a group are a golden-ratio step apart, and the epochs of an item are halves, then quarters
        of the range apart. So every run of neighbours covers the range evenly: a group, its largest images (they are
        the end of it), the copies of a repeated image. So do the epochs of one image. Each group starts at a place
        of its own, drawn from the seed alone: a single step still has the distribution it had, and a run that is
        resumed or goes on for more epochs finds the same places.

        Which copy of a repeated image takes which of the image's places is drawn for each image. A round trains the
        same copy number of every image (phases), and with one order for all of them a round of 29 images x 11 copies
        met five narrow levels only (11 golden steps are almost 4/5 of the range).
        """
        if self.shifts is None:
            copies = Counter(path for path, _ in self.items)
            self.shifts = [None] * len(self)
            for start, stop, *_ in self.groups or [(0, len(self))]:
                rng = random.Random(f"{self.seed}/level/{start}")
                shift = rng.random()
                for i in range(start, stop):
                    path, k = self.items[i]
                    if not k:
                        turn = rng.randrange(copies[path])
                    self.shifts[i] = shift + (i - k - start + (k + turn) % copies[path]) * GOLDEN
        return (self.shifts[item] + halves(epoch)) % 1

    def used(self, number):
        """Images trained at this entry in any epoch."""
        return {self.items[i][0] for epoch in range(self.epochs) for i in range(len(self)) if self.entry(epoch, i) == number}

    def places(self, epoch):
        """For each group, the round of its 1st, 2nd, ... image at every entry: [(start, stop, {entry: [round, ...]})].

        Each round gets the same number of a group's images, or one more or less if they do not divide. What is
        left over goes to the rounds that have the fewest so far, so that rounds stay alike as a whole too.
        This depends on the seed but not on the shuffle, so the steps at which rounds end are known before training.
        """
        if epoch not in self.turns:
            rng, made, rounds = random.Random(f"{self.seed}/{epoch}"), [], range(self.rounds)
            full, given = [0] * self.rounds, {}
            for start, stop, *_ in self.groups or [(0, len(self))]:
                counts = Counter(self.entry(epoch, i) for i in range(start, stop))
                each, more = divmod(stop - start, self.rounds)
                room = [each] * self.rounds
                for r in sorted(rounds, key=lambda r: (full[r], rng.random()))[:more]:
                    room[r] += 1
                full = [x + y for x, y in zip(full, room)]
                turns = {}
                for e in sorted(counts, key=lambda e: (counts[e], e)):  # The most common one fills what is left.
                    have, luck = given.setdefault(e, [0] * self.rounds), [rng.random() for _ in rounds]
                    heap = [(0, have[r], luck[r], r) for r in rounds if room[r]]
                    heapify(heap)
                    took = []
                    for _ in range(counts[e]):
                        mine, before, tie, r = heap[0]
                        took.append(r)
                        room[r] -= 1
                        have[r] += 1
                        if room[r]:
                            heapreplace(heap, (mine + 1, before + 1, tie, r))
                        else:
                            heappop(heap)
                    turns[e] = sorted(took)
                made.append((start, stop, turns))
            self.turns[epoch] = made
        return self.turns[epoch]

    def phases(self, epoch, order):
        """Keep the shuffled order inside each phase. Phases follow the order of the entries, once per round."""
        entry = {item: self.entry(epoch, item) for item in order}
        if self.rounds == 1:
            return sorted(order, key=entry.get)
        turn, copies = {}, Counter(path for path, _ in self.items)
        # Repeats of an image spread over the epoch as well. Single images keep the shuffled order.
        spot = {item: (self.items[item][1] + k / len(order)) / copies[self.items[item][0]] for k, item in enumerate(order)}
        for start, stop, turns in self.places(epoch):
            left = {e: iter(t) for e, t in turns.items()}
            for item in sorted(range(start, stop), key=spot.get):
                turn[item] = next(left[entry[item]])
        return sorted(order, key=lambda item: (turn[item], entry[item]))

    def ends(self, epoch):
        """Steps trained in this epoch when each round ends."""
        sizes = Counter(t for *_, turns in self.places(epoch) for part in turns.values() for t in part)
        return list(accumulate(sizes[k] for k in range(self.rounds)))

    def rates(self, falling):
        """[(factor, last step)] for the learning rate: equal steps down over the last rounds of the whole run."""
        total, out, last = self.rounds * self.epochs, [], 0
        for k in range(total):
            epoch, number = divmod(k, self.rounds)
            factor, end = min(1, (total - k) / (falling + 1)), epoch * len(self) + self.ends(epoch)[number]
            if end == last:  # Fewer images than rounds leave some rounds empty.
                continue
            if out and out[-1][0] == factor:
                out.pop()
            out.append((factor, end))
            last = end
        return out

    def stops(self, every, after=0):
        """Steps at which every `every`-th round of the whole run ends: [(step, rounds done)], after step `after` and
        before the last step. Short epochs of --stop-every-rounds end there. They depend on the seed and the images
        only, so they are known before training, like the rates."""
        last, out = self.rounds * self.epochs, []
        for k in range(every, last, every):
            epoch, number = divmod(k - 1, self.rounds)
            end = epoch * len(self) + self.ends(epoch)[number]
            if after < end < self.epochs * len(self) and (not out or out[-1][0] < end):
                out.append((end, k))
        return out

    def bind(self, group):
        """List the images, then drop those a dataset never serves so they are not cached there."""
        self.group = group
        copies = len(group.datasets) // len(self.entries)
        self.parts = [range(i * copies, (i + 1) * copies) for i in range(len(self.entries))]
        self.paths = [{key: info.absolute_path for key, info in d.image_data.items()} for d in group.datasets]
        found = [self._find(e) for e in range(len(self.entries))]
        counts = {path: len(at) for path, at in found[0].items()}
        for other in found[1:]:
            if {path: len(at) for path, at in other.items()} != counts:
                raise ValueError("--schedule needs every image at every resolution. Remove skip_image_resolution")
        sizes = {info.absolute_path: info.image_size for d in self.parts[0] for info in group.datasets[d].image_data.values()}
        self.arrange({path: (n, sizes[path]) for path, n in counts.items()})
        for number, part in enumerate(self.parts):
            used = self.used(number)
            for d in part:
                data = group.datasets[d].image_data
                for key in [key for key, info in data.items() if info.absolute_path not in used]:
                    del data[key]
            each = sum(self.entry(0, i) == number for i in range(len(self)))
            print(f"--schedule: {self.entries[number][0]}: {each} of {len(self)} steps in epoch 1, "
                  f"{len(used)} images in {self.epochs} epoch(s)", flush=True)

    def _find(self, number):
        """Where each image sits now. sd-scripts reorders its datasets after an epoch's first item."""
        found = {}
        for d in self.parts[number]:
            data = self.group.datasets[d]
            start = self.group.cumulative_sizes[d - 1] if d else 0
            for i, b in enumerate(data.buckets_indices):
                key = data.bucket_manager.buckets[b.bucket_index][b.batch_index]
                found.setdefault(self.paths[d][key], []).append(start + i)
        return found

    def index(self, epoch, item):
        """Dataset index for this item. Call right before it is fetched."""
        order = tuple(d.current_epoch for d in self.group.datasets)
        if self.found is None or self.found[0] != order:
            self.found = order, [self._find(e) for e in range(len(self.entries))]
        path, copy_number = self.items[item]
        return self.found[1][self.entry(epoch, item)][path][copy_number]
