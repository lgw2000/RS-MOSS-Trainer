"""--big-vram: spend spare VRAM on speed. Results stay bit-identical.

The single-pass profiles were sized for 16 GB cards. On a large card this keeps a copy
of the swapped weights in VRAM and may process more attention heads at once.
"""
from statistics import median

import torch

from ..budget import MiB
from .layout import streamable

MIN_VRAM = 40 << 30
SCRATCH = 2560 * MiB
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


def head_choices(n, splits, sms, default):
    """Head groups that should leave fewer SMs idle than the default, most promising first."""
    if not streamable(n, splits):
        return []
    tiles, nr = (n + 63) // 64, (n + 127) // 128 * 128

    def waves(heads):
        return (tiles * heads + sms - 1) // sms / heads

    fits = [h for h in WIDTHS if h * nr * nr < 2**31 and h * nr * nr * 2 <= SCRATCH]
    better = [h for h in fits if h != default and waves(h) < waves(default)]
    return sorted(better, key=lambda h: (waves(h), h))[:3]


def scratch(n, splits, sms):
    """Extra VRAM to leave free before the head group for this length is known."""
    # Any default is at least one head, so this can only overestimate.
    return SCRATCH if head_choices(n, splits, sms, 1) or head_choices(n, splits, sms, 2) else 0


def tune(kernel, n, make, sms, hits):
    """Time the promising head groups on this card. Reject any that is not bit-identical."""
    from triton.errors import TritonError

    from ..policy import Unsupported
    from ..preflight import check_gradients, probe

    default = make(None)
    choices = head_choices(n, kernel.splits, sms, default.heads)
    if not choices:
        return default.heads

    def compare(inputs, ref):
        begin, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
        best, best_ms = default.heads, None
        for heads in (default.heads, *choices):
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
            if best_ms is None or ms < 0.98 * best_ms:
                best, best_ms = heads, ms
        return best

    try:
        return probe(kernel, n, False, compare_variants=compare)
    except torch.cuda.OutOfMemoryError as exc:
        hits[f"skipped_heads_{n}"] = str(exc)[:180]
        return default.heads
