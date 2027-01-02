"""Save and resume inside an epoch, continuing the exact data order and random draws.

sd-scripts restores weights, optimizer and RNG but restarts the epoch. Three things
are missing and stored here: the RNG state behind the epoch's permutation, how many
items were trained, and the Python/NumPy RNG before the item that the loader had
already prefetched. NumPy and Python drive captions and flips during that fetch.
"""

from contextlib import contextmanager
import json
from pathlib import Path
import random
import shutil

import numpy as np
import torch
from torch.utils.data import RandomSampler, dataloader

NAME = "data_position.json"


class Sampler(RandomSampler):
    """Stock permutation, with a record of where it started and what was fetched."""

    plan, epoch = None, 0  # --schedule
    focus = None  # --focus
    captions = None  # --code-first
    levels = None  # --even-noise

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.saved = None
        self.pulled = 0

    def __iter__(self):
        if self.generator is not None:
            raise RuntimeError("Expected the permutation to come from the torch RNG")
        saved, self.saved = self.saved, None
        skip = saved["done"] if saved is not None and saved["done"] < saved["items"] else 0
        if skip:
            # The loader has already taken its own seed. Rebuild this epoch's order,
            # then continue from the draws that followed the last trained step.
            torch.set_rng_state(_tensor(saved["start"]))
        self.start = torch.get_rng_state()
        order = list(super().__iter__())
        epoch, self.epoch = self.epoch, self.epoch + 1
        if self.plan is not None:
            order = self.plan.phases(epoch, order)
        if skip:
            if saved["items"] != len(order):
                raise ValueError(f"The dataset has {len(order)} items, the saved run had {saved['items']}")
            torch.set_rng_state(_tensor(saved["torch"]))
            _set_python(saved["before"])
        self.pulled = skip
        for index in order[skip:]:
            self.before = _get_python()
            self.pulled += 1
            if self.levels is not None:
                self.levels.put(self.plan.level(epoch, index), self.plan.items[index][0])
            yield index if self.plan is None else self.plan.index(epoch, index)

    def position(self, done):
        n = len(self)
        # The loader stays one item ahead, except at the end of an epoch.
        if not 0 < done <= n or self.pulled != min(done + 1, n):
            raise RuntimeError(f"Unexpected data position: {done} trained, {self.pulled} fetched of {n}")
        extra = {} if self.plan is None else {"schedule": self.plan.text, "seed": self.plan.seed}  # The plan's deal depends on the seed.
        if self.focus is not None:
            extra["focus"] = self.focus
        if self.captions is not None:
            extra["captions"] = self.captions
        if self.levels is not None:
            extra["levels"] = f"{self.levels.text}, seed {self.plan.seed}"  # The places depend on the seed.
        return dict(extra, items=n, done=done, start=_hex(self.start),
                    torch=_hex(torch.get_rng_state()), before=self.before)


def _hex(state):
    return state.numpy().tobytes().hex()


def _tensor(text):
    return torch.frombuffer(bytearray.fromhex(text), dtype=torch.uint8)


def _get_python():
    kind, keys, *rest = np.random.get_state()
    return [random.getstate(), [kind, keys.tolist(), *rest]]


def _set_python(state):
    (version, keys, gauss), (kind, array, *rest) = state
    random.setstate((version, tuple(keys), gauss))
    np.random.set_state((kind, np.array(array, dtype=np.uint32), *rest))


@contextmanager
def tracked(saved=None, plan=None, epoch=0, focus=None, captions=None, levels=None):
    """Make shuffling loaders built inside use Sampler. Yields the list of them."""
    made = []
    if saved is not None and saved.get("schedule") != (None if plan is None else plan.text):
        raise ValueError(f"The saved run used --schedule {saved.get('schedule')}. Resume with the same one")
    if saved is not None and plan is not None and "seed" in saved and saved["seed"] != plan.seed:
        raise ValueError(f"The saved run used --seed {saved['seed']}, not {plan.seed}. Resume with the same one")
    if saved is not None and saved.get("focus") != focus:
        raise ValueError(f"The saved run used --focus {saved.get('focus')}, not {focus}. Resume with the same masks and weight")
    if saved is not None and saved.get("captions") != captions:
        raise ValueError(f"The saved run read captions {saved.get('captions') or 'as written'}, not {captions or 'as written'}. Resume with the same --code-first")
    spread = None if levels is None else f"{levels.text}, seed {plan.seed}"
    if saved is not None and saved.get("levels") != spread:
        raise ValueError(f"The saved run had noise levels {saved.get('levels') or 'drawn one by one'}, not {spread or 'drawn one by one'}. "
                         "Resume with the same --even-noise and --seed")

    class Tracked(Sampler):
        def __init__(self, data, *args, **kwargs):
            super().__init__(data if plan is None else range(len(plan)), *args, **kwargs)
            self.saved, self.plan, self.epoch, self.focus, self.captions, self.levels = saved, plan, epoch, focus, captions, levels
            if made:
                raise RuntimeError("Expected a single shuffled training loader")
            made.append(self)

    stock = dataloader.RandomSampler
    dataloader.RandomSampler = Tracked
    try:
        yield made
    finally:
        dataloader.RandomSampler = stock


def write(sampler, folder):
    """Call after train_state.json holds the cumulative step."""
    state = json.loads((Path(folder) / "train_state.json").read_text())
    done = state["current_step"] - (state["current_epoch"] - 1) * len(sampler)
    (Path(folder) / NAME).write_text(json.dumps(sampler.position(done)))


class Snapshots:
    """Write complete state folders only, and keep the newest ones of this run."""

    def __init__(self, output, name, keep=2):
        self.output, self.name, self.keep = Path(output), name, keep
        self.made = []

    def save(self, accelerator, step, prune=True):
        final = self.output / f"{self.name}-step{step:08d}-state"
        partial = final.with_name(final.name + ".partial")
        try:
            accelerator.save_state(str(partial))
        except BaseException:  # A full disk, say: do not leave 14 GB of half a state for the retry to run out on
            shutil.rmtree(partial, ignore_errors=True)
            raise
        partial.rename(final)
        self.made.append(final)
        if prune:
            self.prune()
        return final

    def prune(self):
        while len(self.made) > self.keep:
            shutil.rmtree(self.made.pop(0))
