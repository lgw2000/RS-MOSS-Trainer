"""Run the transfer schedule on simulated CUDA streams. No GPU or PyTorch needed."""

import collections
import contextlib
import random
import sys
import types
import unittest
from pathlib import Path
from unittest.mock import patch

try:
    import numpy as np
except ImportError:
    np = None

ROOT = Path(__file__).resolve().parents[1] / "rs_moss"
BLOCKS, ROWS, WIDTHS = 42, 3, (3072, 3072, 3072, 16384)


class Stream:
    """A queue of closures. Events only order what waits for them."""

    all, current = [], None

    def __init__(self, device=None):
        self.ops, self.waits = [], []
        Stream.all.append(self)

    def add(self, fn):
        self.ops.append((fn, self.waits))
        self.waits = []

    def record_event(self):
        # An event also inherits waits that no operation has consumed yet.
        return [(self, len(self.ops)), *self.waits]

    def wait_event(self, event):
        self.waits = self.waits + event

    def wait_stream(self, other):
        self.wait_event(other.record_event())

    def synchronize(self):
        pass


@contextlib.contextmanager
def use(stream):
    previous, Stream.current = Stream.current, stream
    try:
        yield
    finally:
        Stream.current = previous


class Tensor:
    dtype = "bf16"

    def __init__(self, a, cuda=True):
        self.a, self.is_cuda = a, cuda

    shape = property(lambda self: self.a.shape)
    ndim = property(lambda self: self.a.ndim)
    nbytes = property(lambda self: self.a.size * 2)

    def size(self, i):
        return self.a.shape[i]

    def numel(self):
        return self.a.size

    def is_contiguous(self):
        return True

    def detach(self):
        return Tensor(self.a, self.is_cuda)

    def data_ptr(self):
        return self.a.__array_interface__["data"][0]

    def view(self, shape):
        return Tensor(self.a.reshape(shape), self.is_cuda)

    def view_as(self, other):
        return self.view(other.shape)

    def __getitem__(self, key):
        return Tensor(self.a[key], self.is_cuda)

    def unbind(self, dim):
        return [Tensor(x, self.is_cuda) for x in self.a]

    def copy_(self, src, non_blocking=False):
        dst, src = self.a, src.a
        Stream.current.add(lambda: np.copyto(dst, src))
        return self


def fake_torch():
    def empty(shape, dtype=None, device=None, pin_memory=False):
        return Tensor(np.full(shape, -1, np.int32), not pin_memory)

    return types.SimpleNamespace(
        bfloat16="bf16",
        Tensor=Tensor,
        empty=empty,
        empty_like=lambda t: Tensor(np.full_like(t.a, -1)),
        cuda=types.SimpleNamespace(
            Stream=Stream, current_stream=lambda device=None: Stream.current, stream=use
        ),
        autograd=types.SimpleNamespace(
            graph=types.SimpleNamespace(saved_tensors_hooks=lambda a, b: contextlib.nullcontext())
        ),
    )


def load(edit=lambda source: source):
    package = types.ModuleType("fake_rs")
    package.__path__ = []
    modules = {"torch": fake_torch(), "fake_rs": package}
    with patch.dict(sys.modules, modules):
        for name in ("staging", "reuse"):
            module = types.ModuleType(f"fake_rs.{name}")
            module.__package__ = "fake_rs"
            sys.modules[module.__name__] = module
            exec(compile(edit((ROOT / f"{name}.py").read_text()), name, "exec"), module.__dict__)
            if name == "staging":
                module.available = lambda: 1 << 50
        return module.Reuse


def drain(rng):
    """Execute every stream in a random order that respects only its waits."""
    position = dict.fromkeys(Stream.all, 0)
    weight = {s: rng.choice([0.01, 1, 30]) for s in Stream.all}

    def ready(s):
        return position[s] < len(s.ops) and all(position[d] >= k for d, k in s.ops[position[s]][1])

    while streams := [s for s in Stream.all if ready(s)]:
        s = rng.choices(streams, [weight[x] for x in streams])[0]
        for _ in range(rng.choice([1, 1, 5, 50])):
            if ready(s):
                s.ops[position[s]][0]()
                position[s] += 1
    if any(position[s] != len(s.ops) for s in Stream.all):
        raise AssertionError("deadlock")


def trial(Reuse, seed, steps=2):
    rng = random.Random(seed)
    Stream.all, Stream.current = [], None
    main = Stream.current = Stream()
    hits = collections.Counter()
    store = Reuse("gpu", hits, "host", rows=ROWS)
    corrupt, value, buffers = [], 0, []

    def overwrite_free(graph):
        live = {t.data_ptr() for _, t in store.held}
        if store.pending:
            live.add(store.pending[1].data_ptr())
        live |= {t.data_ptr() for block in graph for t, _ in block if isinstance(t, Tensor)}
        free = [b for b in buffers if b.data_ptr() not in live]
        for b in free:
            main.add(lambda a=b.a: a.fill(-7))
        return free

    for _ in range(steps):
        rows, graph, hooks = rng.choice([ROWS - 1, ROWS]), [], []
        y = types.SimpleNamespace(register_hook=hooks.append)
        for i in range(BLOCKS):
            graph.append([])
            with store.hooks(i, types.SimpleNamespace(shape=(1, rows, 1))):
                for width in WIDTHS:
                    free = [b for b in overwrite_free(graph) if b.a.shape == (rows, width)]
                    if not free:
                        free = [Tensor(np.zeros((rows, width), np.int32))]
                        buffers += free
                    value += 1
                    main.add(lambda a=free[0].a, v=value: a.fill(v))
                    assert store.keep(types.SimpleNamespace(shape=(3072, width)), free[0])
                    graph[-1].append((store.pack(i, free[0]), value))
            store.finish(i, y)
        for i in reversed(range(BLOCKS)):
            hooks[i](None)
            for packed, expected in graph[i]:
                a = store.unpack(packed).a
                main.add(lambda a=a, v=expected: corrupt.append(not (a == v).all()))
            graph[i] = []
            overwrite_free(graph)
        store.check_cycle()
    drain(rng)
    return sum(corrupt), len(corrupt), hits, len(store.pool)


@unittest.skipIf(np is None, "Requires NumPy")
class ReuseTests(unittest.TestCase):
    def test_random_schedules(self):
        for seed in range(6):
            corrupt, reads, hits, pool = trial(load(), seed)
            self.assertEqual((corrupt, reads), (0, 2 * BLOCKS * 4), seed)
            # Three of the 41 offloaded blocks never cross PCIe.
            self.assertEqual((hits["h2d"], hits["parked"], pool), (2 * 38, 2 * 3 * 4, 38))

    def test_detects_missing_wait(self):
        for wait in (
            "self.back.wait_stream(self.main)",
            "self.main.wait_event(self.held[-1][0])",
        ):
            self.assertIn(wait, (ROOT / "reuse.py").read_text())
            broken = load(lambda source: source.replace(wait, "pass"))
            self.assertGreater(sum(trial(broken, seed)[0] for seed in range(4)), 0, wait)

    def test_input_length(self):
        for rows in (0, 4353):
            with self.assertRaises(ValueError):
                load()("gpu", collections.Counter(), "host", rows=rows)


if __name__ == "__main__":
    unittest.main()
