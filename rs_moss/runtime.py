"""Lifetime of one accelerated training run, including all epoch boundaries."""

from contextlib import ExitStack, contextmanager
import torch
from . import replay, training
from .reuse import Reuse


@contextmanager
def activate(model, *, split, rows=Reuse.max_rows):
    off = model.offloader
    if (
        not off.use_pinned_memory
        or off.B != 2
        or off.debug
        or off.forward_only
        or not off.supports_backward
        or not off.cpu_flat
        or type(off.copier).__name__ != "_DirectCopier"
    ):
        raise RuntimeError("requires the frozen, pinned two-slot training offloader")
    with ExitStack() as stack:
        store = None

        def factory(*args):
            nonlocal store
            store = Reuse(*args, rows=rows)
            return store

        hits = stack.enter_context(replay.run(model, factory))
        if split:
            stack.enter_context(training.activate(model, hits, 3))
        det = torch.utils.deterministic
        stack.callback(setattr, det, "fill_uninitialized_memory", det.fill_uninitialized_memory)
        det.fill_uninitialized_memory = False
        print("RS Training Boost", dict(hits), flush=True)

        def check():
            store.check_cycle()

        check.counters = hits
        yield check
        print("RS counters", dict(hits), flush=True)
