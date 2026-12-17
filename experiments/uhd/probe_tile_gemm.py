"""Standalone GEMM producer feasibility probe. Never installs or replaces torch.mm."""
import json
import sys
from statistics import median
from pathlib import Path

import torch
import triton
import triton.language as tl
from rs_moss.tile128 import Encoder, _emit, TileLayout, restore


@triton.jit
def _produce(X, W, D, Y, Off, Meta, Planes, SF, Tail, Counter,
             M, N: tl.constexpr, K: tl.constexpr, BM: tl.constexpr, BK: tl.constexpr):
    row = tl.program_id(0) * BM + tl.arange(0, BM)
    column = tl.program_id(1) * 128 + tl.arange(0, 128)
    lane = tl.arange(0, BK)
    acc = tl.full((BM,128), 0., tl.float32)
    for j in range(0, K // BK):
        k = j * BK + lane
        a = tl.load(X + row[:, None] * K + k[None, :], row[:, None] < M, 0.)
        b = tl.load(W + k[:, None] + column[None, :] * K)
        acc = tl.dot(a, b, acc)
    valid = row < M
    base = tl.where(valid[:, None], acc, 0.).to(tl.bfloat16)
    idx = row[:, None] * N + column[None, :]
    delta = tl.load(D + idx, row[:, None] < M, 0.).to(tl.float32)
    tl.store(Y + idx, base.to(tl.float32) + delta, row[:, None] < M)
    tile = row * (N // 128) + tl.program_id(1)
    capacity = M * (N // 128) * 72
    _emit(base.to(tl.uint16, bitcast=True).to(tl.int32), tile, Off, Meta, Planes,
          SF, Tail, Counter, capacity, BM, False, valid)


@torch.no_grad()
def probe(m, seed):
    n = 3072
    gen = torch.Generator(device='cuda').manual_seed(seed)
    def normal(rows):
        return torch.randn((rows,n), device='cuda', generator=gen, dtype=torch.bfloat16)
    x, w, delta = normal(m), normal(n), normal(m)
    w.mul_(n**-.5)
    delta.mul_(.01)
    ref = torch.mm(x,w.t())
    want = ref + delta
    out = torch.empty_like(delta)
    enc = Encoder(m*n*2, x.device)
    def control():
        b = torch.mm(x,w.t())
        p, layout = enc.finish(b,enc.start(b,(delta,out)))
        return p,layout

    def produce(bm,bk,warps,stages):
        num = m*n//128
        data = enc.data[:num*256]
        enc.count.zero_()
        _produce[(triton.cdiv(m,bm),n//128)](
            x,w,delta,out,data[:4*num].view(torch.int32),data[4*num:8*num],
            data[8*num:56*num].view(torch.int32),data[56*num:184*num],data[184*num:],
            enc.count,m,n,n,bm,bk,num_warps=warps,num_stages=stages,enable_fp_fusion=False)
        enc.length.copy_(enc.count, non_blocking=True)
        torch.cuda.current_stream().synchronize()
        layout = TileLayout(num*128,enc.length.item())
        if layout.size >= data.numel():
            raise RuntimeError('expanded output would need a raw GEMM retry')
        return data[:layout.size], layout
    fns = {'mm_then_pack_add':control}
    for spec in ((32,32,4,3),(64,32,4,3),(64,64,4,3),(128,32,4,3),
                 (64,64,4,2),(64,64,8,2),(64,32,8,4),(128,32,8,3),
                 (128,64,8,2),(32,64,4,3),(64,64,4,4)):
        fns['mm_pack_add_'+'_'.join(map(str,spec))] = lambda spec=spec: produce(*spec)
    rows = {}
    for name,fn in fns.items():
        data, layout = fn()
        restored = torch.empty(layout.words,dtype=torch.bfloat16,device='cuda')
        restore(data,layout,restored)
        def wrong(a,b):
            return (a.view(torch.int16) != b.view(torch.int16)).count_nonzero().item()
        rows[name]=dict(bytes=data.numel(), raw=ref.nbytes, words=ref.numel(),
                        wrong_base=wrong(ref,restored[:m*n].view_as(ref)),
                        wrong_output=wrong(want,out), samples=[])
    assert rows['mm_then_pack_add']['wrong_base']==rows['mm_then_pack_add']['wrong_output']==0
    for i in range(12):
        for name in (list(fns) if i % 2 else list(fns)[::-1]):
            a,b=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
            a.record()
            fns[name]()
            b.record()
            b.synchronize()
            if i>=2:
                rows[name]['samples'].append(a.elapsed_time(b))
    for r in rows.values():
        r['ms']=median(r['samples'])
    print(m,[(k,v['wrong_base'],v['wrong_output'],round(v['ms'],3)) for k,v in rows.items()])
    return rows


if __name__ == "__main__":
    torch.use_deterministic_algorithms(True)
    torch.utils.deterministic.fill_uninitialized_memory=False
    data = dict(gpu=torch.cuda.get_device_name(), torch=torch.__version__, shapes={})
    for m in (32414,32415,16399):
        data['shapes'][m] = probe(m,731+m)
    Path(sys.argv[1]).write_text(json.dumps(data,indent=2)+'\n')
