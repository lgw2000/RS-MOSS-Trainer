"""--schedule: split every epoch into resolution phases, training each image once.

"2560:3,3072:1" trains the first 75% of each epoch at a 2560 x 2560 area and the last 25%
at 3072 x 3072. sd-scripts picks a bucket with the image's own aspect ratio at each size.
The images of a phase change every epoch: over four epochs, each one is trained three
times at 2560 and once at 3072.
"""
import copy
from fractions import Fraction
import math
import random
import re

STEP = 16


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


class Plan:
    def __init__(self, text, epochs, seed):
        self.entries = parse(text)
        self.slots = cycle(self.entries)
        self.epochs, self.seed = epochs, seed
        self.text = ",".join(f"{size}:{weight}" for size, weight in self.entries)
        self.items = []
        self.found = None

    def __len__(self):
        return len(self.items)

    def entry(self, epoch, item):
        # Consecutive items differ, so repeats of an image spread over resolutions too.
        return self.slots[(item + epoch) % len(self.slots)]

    def phases(self, epoch, order):
        """Keep the shuffled order inside each phase. Phases follow the order of the entries."""
        return sorted(order, key=lambda item: self.entry(epoch, item))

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
        paths = sorted(counts)
        random.Random(self.seed).shuffle(paths)
        self.items = [(path, k) for path in paths for k in range(counts[path])]
        for number, part in enumerate(self.parts):
            used = {self.items[i][0] for i in range(len(self)) for epoch in range(self.epochs)
                    if self.entry(epoch, i) == number}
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
