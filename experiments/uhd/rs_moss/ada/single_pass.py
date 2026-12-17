"""Opt-in mixed 1K training. Keep the original graph, spill selected tensors once.
Each saved projection weight refers to its block, never to a recycled ring slot.
"""

from contextlib import ExitStack, contextmanager
from functools import partial

import torch

from rs_moss import staging, training
from rs_moss.ops import adapter, packed
from rs_moss.transfer import Weights

from . import ROWS

MiB = 1 << 20


class Slot:
    def __init__(self, source, host=None):
        self.host = host
        self.x = None if host is not None else source.detach()

    def load(self):
        return self.x


class Derived:
    def __init__(self, fn, source, heads=False):
        self.heads = heads
        self.fn = fn
        self.src = source
        self.x = None

    def load(self):
        if self.x is None:
            with torch.no_grad():
                self.x = self.fn(self.src.load())
        return self.x


class Graph:
    def __init__(self, device, hits, weights):
        self.hits = hits
        self.weights = weights
        self.device = device
        self.main = torch.cuda.current_stream(device)
        self.out = torch.cuda.Stream(device=device)
        self.back = torch.cuda.Stream(device=device)
        self.pool = []
        self.held = []
        self.slots = {}
        # One block of H2D lookahead. The first five saved activations per
        # block and the entire final block stay on device.
        self.ahead = 1
        self.local = 5
        self.tail = 1
        self.limit = 13312 * MiB
        self.allocated = 0
        self.reset()

    def reset(self):
        self.row = self.weights.start(self, "r")
        self.row.update(returned=0, flash=0, local_bytes=0, derived=0)
        self.active = 0
        self.at = 0
        self.offset = 0
        self.ready = {}

    def reserve(self, t):
        # Flat pinned pages. Reused only after the previous H2D stream has joined.
        size = t.numel()
        if self.offset + size > 128 * MiB:
            self.at += 1
            self.offset = 0
        if self.at >= len(self.pool):
            if (
                self.allocated + 256 * MiB > self.limit
                or staging.available() < 10 << 30
                or size > 128 * MiB
            ):
                raise MemoryError("pinned host budget exceeded")
            self.pool.append(torch.empty(128 * MiB, dtype=torch.bfloat16, pin_memory=True))
            self.allocated += 256 * MiB
        target = self.pool[self.at][self.offset : self.offset + size]
        self.offset += size
        return target.as_strided(t.shape, t.stride())

    def save(self, t):
        if not (
            t.dtype == torch.bfloat16
            and (t.is_contiguous() or t.ndim == 4 and t.transpose(1, 2).is_contiguous())
        ):
            raise ValueError(("unsupported activation", t.shape, t.stride(), t.dtype))
        n = len(self.slots[self.i])

        if self.i >= 42 - self.tail or n < self.local:
            slot = Slot(t)
            self.row["local_bytes"] += t.nbytes
        else:
            dest = self.reserve(t)
            slot = Slot(t, dest)
            self.out.wait_stream(self.main)
            with torch.no_grad(), torch.cuda.stream(self.out):
                dest.copy_(t, non_blocking=True)
                done = self.out.record_event()
            self.row["a_sent"] += t.nbytes
            self.row["a_raw"] += t.nbytes
            self.row["a_calls"] += 1
            # Back-pressure bounds outstanding D2H tensors on the main allocator.
            self.held.append((done, t.detach()))
            while len(self.held) > 4:
                self.main.wait_event(self.held.pop(0)[0])
        self.slots[self.i].append(slot)
        return slot

    def pack(self, t):
        if t.nbytes < 4 * MiB:
            return t.detach()
        key = t.data_ptr()
        if key in self.mods:
            if not t.is_set_to(self.mods[key].weight.T):
                raise ValueError(("weight view", t.shape, t.stride()))
            return self.mods[key]
        if key not in self.saved:
            self.saved[key] = self.save(t)
            self.refs.append(t.detach())
        return self.saved[key], t.shape, t.stride()

    def unpack(self, obj):
        if isinstance(obj, torch.Tensor):
            return obj
        if isinstance(obj, torch.nn.Module):
            w = obj.weight
            if w.device != self.device:
                raise RuntimeError("missing frozen weight")
            return w.T
        slot, shape, stride = obj
        if isinstance(slot, Derived) and slot.heads:
            k = slot.load()
            if k.shape != shape or not k.is_contiguous() or stride[1:] != (128, 3072, 1):
                raise ValueError("unexpected saved K view")
            return k
        return slot.load().as_strided(shape, stride)

    def derive(self, source, output, fn, *, heads=False):
        self.saved[output.data_ptr()] = Derived(fn, self.saved[source.data_ptr()], heads)
        self.refs.append(output.detach())
        self.row["derived"] += 1
        return output

    def fetch(self, i):
        self.back.wait_stream(self.main)
        for s in self.slots[i]:
            if s.host is not None:
                s.x = torch.empty_strided(
                    s.host.shape, s.host.stride(), device=self.device, dtype=s.host.dtype
                )
                with torch.cuda.stream(self.back):
                    s.x.copy_(s.host, non_blocking=True)
                self.row["returned"] += s.host.nbytes
        self.ready[i] = self.back.record_event()

    def backward(self, i, grad):
        if self.active != i + 1 or torch.cuda.current_stream() != self.main:
            raise RuntimeError("unexpected backward schedule")
        self.active = i
        if i == 41:
            self.back.wait_stream(self.out)
            for j in range(i, max(-1, i - self.ahead - 1), -1):
                self.fetch(j)
        elif i >= self.ahead:
            self.fetch(i - self.ahead)
        self.main.wait_event(self.ready.pop(i))
        del self.slots[i]
        return grad

    def forward(self, i, b, old, x, rope, mod, attn):
        if (
            i != self.active
            or not x.requires_grad
            or x.shape[1] not in ROWS
            or not torch.is_grad_enabled()
        ):
            raise ValueError(
                f"--ada-1k requires lengths {ROWS} and one ordered training pass. "
                f"Got {x.shape} in block {i} (expected {self.active}). "
                "For other lengths, restart without --ada-1k."
            )
        if i == 0:
            self.hits["checkpoint_pass"] += 1
            self.out.wait_stream(self.back)
            self.row["rows"] = x.shape[1]
        self.i = i
        self.active += 1
        self.slots[i] = []
        self.saved = {}
        self.refs = []
        self.mods = {m.weight.data_ptr(): m for m in b.proj.children()}
        with torch.autograd.graph.saved_tensors_hooks(self.pack, self.unpack):
            y = self.run(b, x, rope, mod, attn, hits=self.hits)
        self.refs.clear()
        self.saved.clear()
        self.mods.clear()
        if len(self.slots[i]) != 7:
            raise RuntimeError(("unexpected activation count", len(self.slots[i]), self.row))
        if i == 41:
            self.main.wait_stream(self.out)
            self.held.clear()
        y.register_hook(partial(self.backward, i))
        return y

    def close(self):
        self.out.synchronize()
        self.back.synchronize()
        self.main.synchronize()
        self.pool.clear()

    def __call__(self):
        if self.active or self.slots or self.ready or self.row["a_sent"] != self.row["returned"]:
            raise RuntimeError("incomplete single pass")
        self.stats = dict(self.row, allocated=self.allocated)
        self.reset()


@contextmanager
def activate(model, *, split):
    from rs_moss import routing

    from . import cached, ffn, joint, rank32
    from .matmul import tuned
    from .producer import Producer
    from .replay import reuse

    if not split or model.blocks_to_swap != 18:
        raise ValueError("Ada 1K requires split backward and 18 swapped blocks")
    with ExitStack() as stack:
        hits = stack.enter_context(adapter.run(model))
        stack.enter_context(tuned(hits))
        cached.attach(stack)
        det = torch.utils.deterministic
        stack.callback(setattr, det, "fill_uninitialized_memory", det.fill_uninitialized_memory)
        det.fill_uninitialized_memory = False
        weights = Weights(model, "r")
        weights.engine.submit = weights.submit
        stack.callback(setattr, weights.engine, "submit", weights.old)
        stack.callback(weights.engine.sync)
        graph = Graph(model.device, hits, weights)
        stack.callback(graph.close)
        graph.counters = hits

        def variant(kernel, n, name):
            runner = routing.variant(kernel, n, name)
            if name == "wide":
                hits["producer_" + str(n)] += 1
                return Producer(runner)
            return runner

        checked = training._bind(routing.qualify, variant=variant)
        sdpa = training._bind(training.make_sdpa, qualify=checked)(hits)

        def modulation(layer, x, s, b, hits):
            return reuse(graph, layer, x, s, b, None, branch=True)

        feed_forward = ffn.bind(modulation)

        def residual(b, x, rope, mod, attn, *, hits):
            shift, scale, gate = mod.unbind(1)[:3]
            y, skip = modulation(b.norm1, x, scale, shift, hits)
            q, k, v = joint.group(b, y, hits)
            q = reuse(graph, b.q_norm, q, None, None, rope)
            k = reuse(graph, b.k_norm, k, None, None, rope, heads=True)
            if (
                attn.split_attn
                or attn.attn_mode != "torch"
                or q.size(0) != 1
                or (
                    attn.attention_mask is not None
                    and (
                        attn.seqlens is None
                        or attn.seqlens.item() != q.size(1)
                        or attn.max_seqlen != q.size(1)
                    )
                )
            ):
                raise ValueError("expected a full, unpadded batch")
            a = sdpa(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2))
            graph.row["flash"] += 1
            z = packed.project(b.proj.o, a.transpose(1, 2).flatten(2), skip, gate, hits)
            return feed_forward(b, z, mod, hits=hits)

        graph.run = residual
        for i, block in enumerate(model.layers):
            for layer in block.proj.children():
                adapter._override(
                    stack,
                    layer,
                    partial(rank32.install, hits=hits, shared=layer in (block.proj.q, block.proj.k)),
                )
                layer.forward.rs_epilogue = True
            adapter._override(stack, block, partial(graph.forward, i))
        yield graph
