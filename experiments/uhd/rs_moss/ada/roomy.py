"""--big-vram: spend spare VRAM on speed. Results stay bit-identical.

The single-pass profiles were sized for 16 GB cards. On a large card this keeps a copy
of the swapped weights in VRAM and may process more attention heads at once.
"""
from statistics import median

import torch

from ..budget import MiB
from .layout import layout, streamable

MIN_VRAM = 40 << 30
SCRATCH = 2560 * MiB
# Two heads at 3072 x 3072 and four at 2560 x 2560. Used only while the activation layout stays the same.
LARGE = 5632 * MiB
WIDTHS = (1, 2, 3, 4, 6, 8, 12)


def host_budget(rank):
    """MiB of pinned RAM for whole 3072 x 3072 images on a 96 GB card. Higher ranks displace activations."""
    return 32768 + 60 * max(0, rank - 32)


def keep_weights(weights, bank=None):
    """Serve block swaps from VRAM. The ring buffers and their event order do not change."""
    device = weights.off.device
    if bank is not None:
        bank.host = {key: [_copy(t, device) for t in pair] for key, pair in bank.host.items()}
        return sum(t.nbytes for pair in bank.host.values() for t in pair)
    engine = weights.engine
    masters = dict(weights.off.cpu_flat)
    local = {key: _copy(t, device) for key, t in masters.items()}

    def submit(key, dst_flat, src_flat, gate_event=None):
        if src_flat is not masters[key]:
            raise RuntimeError("unexpected offloader source")
        with torch.cuda.stream(engine.copy_stream):
            if gate_event is not None:
                engine.copy_stream.wait_event(gate_event)
            dst_flat.copy_(local[key], non_blocking=True)
            engine._events[key] = engine.copy_stream.record_event()

    weights.old = submit
    return sum(t.nbytes for t in local.values())


def _copy(source, device):
    out = source.to(device, copy=True)
    if not torch.equal(out.cpu(), source):
        raise RuntimeError("weight copy differs from its source")
    return out


def head_choices(n, splits, sms, default, *, above=0, limit=SCRATCH):
    """Head groups that should leave fewer SMs idle than the default, most promising first."""
    if not streamable(n, splits):
        return []
    tiles, nr = (n + 63) // 64, (n + 127) // 128 * 128

    def waves(heads):
        return (tiles * heads + sms - 1) // sms / heads

    # Same bound as dq_tiles.indexable, which cannot be imported without Triton.
    fits = [h for h in WIDTHS if (h - 1) * nr * nr < 2**31 and above < h * nr * nr * 2 <= limit]
    better = [h for h in fits if h != default and waves(h) < waves(default)]
    return sorted(better, key=lambda h: (waves(h), h))[:3]


def scratch(n, splits, sms):
    """Extra VRAM to leave free before the head group for this length is known."""
    # Any default is at least one head, so this can only overestimate.
    return SCRATCH if head_choices(n, splits, sms, 1) or head_choices(n, splits, sms, 2) else 0


def larger(n, splits, sms):
    """Head groups beyond the usual scratch."""
    return head_choices(n, splits, sms, 1, above=SCRATCH, limit=LARGE)


def has_room(n, splits, sms, budget, host, decision):
    """Whether the larger groups fit without moving one more activation to RAM.

    The budget already excludes scratch(). Reserve only what they need on top of the usual group.
    """
    heads = max(larger(n, splits, sms), default=0)
    if not heads or decision is None:
        return False
    one = ((n + 127) // 128 * 128) ** 2 * 2
    # Without its own reserve, the usual group is at least one head within the layout's margin.
    more = heads * one - (scratch(n, splits, sms) or one)
    return layout(n, budget - more, host) == decision


def group(make, choice, room):
    """Build the best runner. A later step without room must verify and use the usual group."""
    usual, best = choice
    runner = make(best)
    runner.usual = usual
    runner.stale = lambda: runner.heads != usual and not room()
    return runner


def verify(runner, n, measure, *, probe, hits, **kw):
    """Check a runner at this exact length. A larger group that fails gives way to the usual one."""
    from triton.errors import TritonError

    from ..policy import Unsupported

    if getattr(runner, "usual", None) not in (None, runner.heads):
        try:
            return probe(runner, n, measure, **kw)
        except (Unsupported, TritonError, torch.cuda.OutOfMemoryError) as exc:
            hits[f"skipped_heads{runner.heads}_{n}"] = str(exc)[:180]
        runner.heads = hits[f"ds_heads_{n}"] = runner.usual
    return probe(runner, n, measure, **kw)


def tune(kernel, n, make, sms, hits, large=False):
    """Time the promising head groups on this card. Reject any that is not bit-identical.

    Returns the best group within the usual scratch, then the best of all.
    """
    from triton.errors import TritonError

    from ..policy import Unsupported
    from ..preflight import check_gradients, probe

    default = make(None)
    choices = head_choices(n, kernel.splits, sms, default.heads)
    extra = larger(n, kernel.splits, sms) if large else []
    if not choices and not extra:
        return default.heads, default.heads

    def compare(inputs, ref):
        begin, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
        usual = best = default.heads
        best_ms = None
        for heads in (default.heads, *choices, *extra):
            times = []
            try:
                runner = make(heads)
                for turn in range(4):
                    begin.record()
                    actual = runner(*inputs)
                    end.record()
                    end.synchronize()
                    check_gradients(actual, ref, n)
                    del actual
                    if turn:  # The first call compiles.
                        times.append(begin.elapsed_time(end))
            except (Unsupported, TritonError, torch.cuda.OutOfMemoryError) as exc:
                hits[f"skipped_heads{heads}_{n}"] = str(exc)[:180]
                continue
            ms = median(times)
            hits[f"heads{heads}_ms_{n}"] = ms
            # A larger group must beat a measured usual one.
            if (heads not in extra) if best_ms is None else (ms < 0.98 * best_ms):
                best, best_ms = heads, ms
            if heads not in extra:
                usual = best
        return usual, best

    try:
        return probe(kernel, n, False, compare_variants=compare)
    except torch.cuda.OutOfMemoryError as exc:
        hits[f"skipped_heads_{n}"] = str(exc)[:180]
        return default.heads, default.heads
