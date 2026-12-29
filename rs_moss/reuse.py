"""Single-GPU cache for the frozen Q/K/V outputs. One forward, one backward."""

import torch
from .staging import Store


class Reuse(Store):
    max_rows = 4352
    # The three H2D slots are idle during forward. Blocks 38-40 are the first
    # ones backward needs, so park them there and skip their PCIe round trip.
    parked = 38

    def __init__(self, device, hits, mode, rows=None):
        if mode != "host":
            raise ValueError(mode)
        if rows is not None:
            if not 0 < rows <= self.max_rows:
                raise ValueError("unexpected input length")
            self.max_rows = rows
        super().__init__(device, hits, "qkv", groups=(19, 19))
        self.slots.append(torch.empty_like(self.slots[0]))
        self.held = []
        self.sent_bytes = self.returned_bytes = self.returns = 0

    def check_cycle(self):
        if (
            self.active
            or self.pending
            or self.held
            or self.target is not None
            or self.forward_index
            or self.next_backward != -1
        ):
            raise RuntimeError("Incomplete forward/backward transfer cycle")
        if (
            self.returns != self.parked
            or self.sent_bytes == 0
            or self.sent_bytes != self.returned_bytes
        ):
            raise RuntimeError("Unexpected activation reload count or size")
        self.sent_bytes = self.returned_bytes = self.returns = 0

    def keep(self, rhs, result):
        if rhs.shape == (3072, 3072) and self.part >= len(self.widths) - 1:
            return False
        return super().keep(rhs, result)

    def pack(self, i, t):
        if self.target is None or t.data_ptr() != self.target:
            return super().pack(i, t)
        # Several copies may be in flight. Wait only when the next block
        # needs to recycle a source, never between Q, K and V in one block.
        self.pending = None
        if self.part == len(self.widths) - 1 and self.held:
            self.main.wait_event(self.held[-1][0])
            self.held.clear()
        if self.parked <= i < self.blocks - 1:
            return self.park(i, t)
        result = super().pack(i, t)
        if i < self.parked:
            self.sent_bytes += t.nbytes
            self.held.append(self.pending)
        return result

    def park(self, i, t):
        self.check(t)
        self.target = None
        self.part += 1
        start = self.offset
        self.offset += t.numel()
        # The slot's last reader ran on this stream in the previous backward.
        slot = self.slots[i % 3]
        slot[start : self.offset].view_as(t).copy_(t.detach())
        if self.part == len(self.widths):
            self.active[i] = (None, slot[: self.offset])
        self.hits["parked"] += 1
        return i, start, self.offset, t.shape

    def fetch(self, j):
        written, cpu = self.active[j]
        self.returned_bytes += cpu.nbytes
        self.returns += 1
        buf = self.slots[j % 3][: cpu.numel()]
        self.back.wait_stream(self.main)
        self.back.wait_event(written)
        with torch.cuda.stream(self.back):
            buf.copy_(cpu, non_blocking=True)
            self.active[j] = (self.back.record_event(), buf)
        self.hits["h2d"] += 1

    def finish(self, i, y):
        self.forward_index += 1
        if i == self.blocks - 1:
            if self.held:
                raise RuntimeError("activation source was not released")
            self.pending = None
            self.next_backward = i

        def prefetch(grad):
            if i != self.next_backward or self.main != torch.cuda.current_stream(self.device):
                raise RuntimeError("unexpected backward order/stream")
            self.next_backward -= 1
            # Block i+1 has finished with this slot.
            if 0 <= i - 2 < self.parked:
                self.fetch(i - 2)
            if i == 0:
                self.forward_index = 0
            return grad

        y.register_hook(prefetch)

    def close(self):
        super().close()
        self.held.clear()
