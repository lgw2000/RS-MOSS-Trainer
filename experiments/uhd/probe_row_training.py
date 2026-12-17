"""Paired GPU timings for the MOSS forward path with resident BF16 weights.

Same operands for both schedules. Time includes the wait for packet length.
It excludes PCIe traffic, preparing weights, computing the LoRA delta, and
backward. The training audit measures the full loop separately.
"""
import argparse
import json
import os
from pathlib import Path
from statistics import median
from time import perf_counter
from types import SimpleNamespace

import torch
import triton
from safetensors import safe_open

from probe_packed import MODEL
from rs_moss.ops.qk_encode import Rotary
from rs_moss.ops.row_encode import prepare
from rs_packets.tile128 import Encoder, restore


def check(a, b):
    if a.shape != b.shape or a.dtype != b.dtype or not torch.equal(a.view(torch.uint8), b.view(torch.uint8)):
        raise RuntimeError('different tensor bytes')


@torch.no_grad()
def trial(m, layer, key, args, fallback=False):
    rng = torch.Generator(device='cuda').manual_seed(7051 + m)

    def rand(*shape):
        return torch.randn(shape, dtype=torch.bfloat16, device='cuda', generator=rng)

    x, delta = rand(1, m, 3072), rand(1, m, 3072).mul_(0.01)
    scale, rope = rand(128), rand(1, m, 128)
    if fallback:
        # Identity projection has one large exponent per tile, 127 escapes.
        w = torch.eye(3072, device=x.device, dtype=x.dtype)
        x.zero_()
        x[..., ::128] = 1
    else:
        with safe_open(args.model, framework='pt') as f:
            w = f.get_tensor(f'layers.{layer}.proj.qkv.weight').chunk(3)['qkv'.index(key)].cuda()
    enc = Encoder(x.nbytes, x.device)
    store = SimpleNamespace(projection_rows=args.rows, main=torch.cuda.current_stream(),
                            row_tests={}, row={'row_rejected':0}, encode_stream=torch.cuda.Stream())
    def linear(t):
        return torch.nn.functional.linear(t, w)

    def run(rows):
        if rows:
            producer = prepare(store, x, w, linear)
            if producer is None:
                raise RuntimeError('row GEMM failed first-use comparison')
            base = producer.base
        else:
            base = linear(x).view(-1,3072)
        add = Rotary(delta, scale, rope) if key != 'v' else (delta, torch.empty_like(delta))
        if rows:
            producer.add = add
        data, layout = enc.finish(base, enc.start(base, producer if rows else add))
        return base, data, layout, add.result if key != 'v' else (add[1],)

    ref, _, expected, live = run(False)
    if fallback != (expected is None):
        raise RuntimeError('unexpected packet type')
    buf = torch.empty_like(ref)

    def verify():
        base, data, layout, act = run(True)
        check(base, ref)
        if layout != expected:
            raise RuntimeError('wrong length')
        if layout is None:
            check(data.view_as(ref.view(torch.uint8)), ref.view(torch.uint8))
        else:
            restore(data, layout, buf)
            check(buf, ref)
        for a, b in zip(act, live, strict=True):
            check(a, b)

    verify()
    result = dict(m=m, layer=layer, key=key, fallback=fallback,
                  packet_bytes=expected.size if expected else ref.nbytes)
    if fallback:
        return result
    timings = [[], []]
    for i in range(4 + args.pairs):
        for rows in (i % 2, 1 - i % 2):
            torch.cuda.synchronize()
            t = perf_counter()
            run(rows)
            ms = (perf_counter() - t)*1000
            if i >= 4:
                timings[rows].append(ms)
    verify()
    old, new = timings
    result.update(control_ms=old, rows_ms=new, median_ms=[median(old),median(new)],
                  wins=sum(b<a for a,b in zip(old,new)), saved_percent=100*(1-median(new)/median(old)))
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('output', type=Path)
    p.add_argument('--model', default=MODEL)
    p.add_argument('--rows', type=int, required=True)
    p.add_argument('--pairs', type=int, default=24)
    args = p.parse_args()
    if (args.pairs < 2 or args.pairs % 2 or not 128 <= args.rows <= 16384 or args.rows % 128
            or torch.cuda.device_count() != 1 or os.getenv('CUBLAS_WORKSPACE_CONFIG') != ':4096:8'):
        raise ValueError('need one deterministic GPU, a valid row size and balanced pairs')
    torch.use_deterministic_algorithms(True)
    torch.utils.deterministic.fill_uninitialized_memory = False
    records = []
    for key in 'qkv':
        records.append(trial(args.rows*2 + 1, None, key, args, fallback=True))
    for m, layer in ((32414,18), (32415,41)):
        for key in 'qkv':
            r = trial(m, layer, key, args)
            print(m, key, r['median_ms'], r['wins'], flush=True)
            records.append(r)
    report = dict(gpu=torch.cuda.get_device_name(), torch=torch.__version__, triton=triton.__version__,
                  warmup_pairs=4, pairs=args.pairs, rows=args.rows, cases=records)
    args.output.write_text(json.dumps(report, indent=2)+'\n')


if __name__ == '__main__':
    main()
