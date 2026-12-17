"""Validate the optional rotary producer and time matched encode + rotary calls."""
import json
from pathlib import Path
from statistics import median
import sys

import torch
from rs_moss.ops import fused_norm as norm
from rs_moss.ops.qk_encode import Rotary
from rs_moss import packets
from verify_qk_kernel import check


@torch.no_grad()
def trial(rows, kind):
    gen = torch.Generator(device='cuda').manual_seed(445+rows)
    def rand(*size):
        return torch.randn(size, device='cuda', generator=gen, dtype=torch.bfloat16)
    base, delta = rand(2, 1, rows, 3072).unbind()
    w, r = rand(128), rand(1, rows, 128)
    if kind == 'zeros':
        base.zero_()
        base[...,1::2] = -0.
        delta.fill_(-0.)
    elif kind == 'fallback':
        base.zero_()
        base[..., ::128] = 1.
    enc = packets.encoder(base.nbytes, base.device, 'tile128')
    def baseline():
        added = torch.empty_like(delta)
        event = enc.start(base, (delta, added))
        x = added.view(1, rows, 24, 128)
        inv = x.new_empty(x.numel()//128, dtype=torch.float32)
        out = norm._launch(x, w, inv, None, 1.e-6, r=r)
        return enc.finish(base, event), (x,inv,out)
    def producer():
        add = Rotary(delta,w,r)
        data = enc.finish(base, enc.start(base,add))
        return data, add.result
    (refdata, reflayout), ref = baseline()
    (data, layout), actual = producer()
    assert layout == reflayout and ((layout is None) == (kind == 'fallback'))
    restored = torch.empty_like(base)
    packets.restore(data,layout,restored)
    check(base,restored,'projection')
    for a,b,label in zip(ref,actual,('post-add','inv','out'),strict=True):
        check(a,b,label)
    grad = rand(*ref[2].shape)
    def back(t):
        return norm._launch(t[0], w, t[1], grad, 1.e-6, r=r)
    check(back(ref),back(actual),'backward')
    rec = dict(rows=rows,kind=kind,raw=base.nbytes,stored=data.nbytes,exact=True)
    del ref,actual,grad,restored
    if rows >= 32000:
        samples = {'baseline':[], 'producer':[]}
        for i in range(14):
            for fn in ((baseline,producer) if i%2 else (producer,baseline)):
                a,b = (torch.cuda.Event(enable_timing=True) for _ in range(2))
                a.record()
                fn()
                b.record()
                b.synchronize()
                if i>=4:
                    samples[fn.__name__].append(a.elapsed_time(b))
        rec['samples'] = samples
        rec['median_ms'] = {name:median(v) for name,v in samples.items()}
    print(rows,kind,rec.get('median_ms'),flush=True)
    return rec


if __name__=='__main__':
    if not __debug__ or torch.cuda.device_count()!=1:
        raise RuntimeError('one GPU and assertions required')
    torch.use_deterministic_algorithms(True)
    torch.utils.deterministic.fill_uninitialized_memory = False
    runs = [trial(*t) for t in ((1,'zeros'),(63,'fallback'),(177,'rand'),(32414,'rand'),(32415,'rand'))]
    Path(sys.argv[1]).write_text(json.dumps(dict(gpu=torch.cuda.get_device_name(),runs=runs), indent=2)+'\n')
