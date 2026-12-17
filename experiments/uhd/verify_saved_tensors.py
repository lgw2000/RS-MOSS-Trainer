"""Small in-memory forward/backward/AdamW test independent of MOSS and sd-scripts."""
from contextlib import nullcontext
from dataclasses import asdict
import json
from pathlib import Path
import sys

import torch
import torch.nn.functional as F

from rs_packets import TensorStore, saved_tensors


def snapshot(values):
    return [x.detach().contiguous().reshape(-1).view(torch.uint8).clone() for x in values]


def trial(store, dtype, host, budget):
    torch.manual_seed(7423)
    linear = lambda a, b: torch.nn.Linear(a, b, device=store.device, bias=False)
    qkv, up, down = linear(128, 384), linear(128, 384), linear(384, 128)
    params = [qkv.weight, up.weight, down.weight]
    opt = torch.optim.AdamW(params, lr=0.0001, foreach=False)
    states, records = [], []
    for length in (129, 257, 129):
        opt.zero_grad(set_to_none=True)
        x = torch.randn(1, length, 128, device=store.device, dtype=dtype, requires_grad=True)
        ctx = (nullcontext() if host is None else
               saved_tensors(store, budget=budget, minimum=1024, host=host))
        with ctx as stats, torch.autocast('cuda', dtype=dtype):
            q, k, v = qkv(x).reshape(1, length, 3, 4, 32).permute(2,0,3,1,4).unbind(0)
            logits = (q @ k.transpose(-1,-2)) * (32 ** -0.5)
            z = torch.softmax(logits.float(), dim=-1).to(dtype) @ v
            a = x + z.transpose(1,2).reshape_as(x)
            y = a + down(F.silu(up(a)))
            loss = y.float().square().mean()
        loss.backward()
        assert all(torch.isfinite(t).all() for t in (y,x.grad,*[p.grad for p in params]))
        opt.step()
        states.append(snapshot([y, loss, x.grad, *params, *[p.grad for p in params],
                                *[v for p in params for v in opt.state[p].values()],
                                torch.cuda.get_rng_state()]))
        if stats:
            assert stats.calls == stats.skipped + stats.over_budget + stats.incompressible + stats.packed
            assert stats.packet_bytes <= budget and stats.restored == stats.packed > 0
            assert stats.original_bytes > stats.packet_bytes > 0
            if budget < 1 << 20:
                assert stats.over_budget > 0
            records.append(asdict(stats))
    return states, records


def main():
    if not __debug__ or torch.cuda.device_count() != 1:
        raise RuntimeError("expect one device with assertions enabled")
    torch.use_deterministic_algorithms(True)
    store = TensorStore(64 << 10)
    runs = []
    for dt in (torch.bfloat16, torch.float16):
        ref, _ = trial(store, dt, None, 0)
        for host, budget in [(False, 8 << 20), (True, 8 << 20), (True, 128 << 10)]:
            states, records = trial(store, dt, host, budget)
            for i,(a,b) in enumerate(zip(ref, states, strict=True)):
                for j,(x,y) in enumerate(zip(a, b, strict=True)):
                    assert torch.equal(x, y), (dt,host,budget,i,j)
            runs.append(dict(dtype=str(dt),host=host,budget=budget,exact=True,
                             checks=sum(map(len,states)),steps=records))
    out = dict(gpu=torch.cuda.get_device_name(),runs=runs)
    Path(sys.argv[1]).write_text(json.dumps(out,indent=2)+"\n")
    print(out['gpu'],[(r['dtype'],r['host'],r['budget'],r['checks']) for r in runs])


if __name__ == '__main__':
    main()
