"""Single-GPU cache for the frozen Q/K/V outputs. One forward, one backward."""

import torch
from .staging import Store


class Reuse(Store):
    max_rows = 4352

    def __init__(self, device, hits, mode):
        if mode != "host":
            raise ValueError(mode)
        super().__init__(device, hits, "qkv")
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
            self.returns != self.blocks - 1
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
        if i < self.blocks - 1 and self.part == len(self.widths) - 1 and self.held:
            self.main.wait_event(self.held[-1][0])
            self.held.clear()
        result = super().pack(i, t)
        if i < self.blocks - 1:
            self.sent_bytes += t.nbytes
        if self.pending:
            self.held.append(self.pending)
        return result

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
            self.main.wait_event(self.held[-1][0])
            self.pending = None
            self.held.clear()
            self.next_backward = i

        def prefetch(grad):
            if i != self.next_backward or self.main != torch.cuda.current_stream(self.device):
                raise RuntimeError("unexpected backward order/stream")
            self.next_backward -= 1
            if i == self.blocks - 1:
                self.fetch(i - 1)
            if i >= 2:
                self.fetch(i - 2)
            if i == 0:
                self.forward_index = 0
            return grad

        y.register_hook(prefetch)

    def close(self):
        super().close()
        self.held.clear()
