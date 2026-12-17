"""Microbenchmark dQ read layout with real UHD strides and a fixed reduction order."""
import json
from statistics import median
from pathlib import Path
import torch
import triton
from triton.errors import TritonError
from rs_moss.query import dq
from rs_moss.det import Waves, scale


@torch.no_grad()
def run(n):
    dev = torch.device('cuda',0)
    torch.use_deterministic_algorithms(True)
    torch.utils.deterministic.fill_uninitialized_memory=False
    kernel = Waves(dev)
    rng = torch.Generator(device=dev).manual_seed(n+123)
    q,k,v,dy=[torch.randn((1,n,24,128),generator=rng,device=dev,dtype=torch.bfloat16).transpose(1,2) for _ in range(4)]
    _,l,*_ = torch.ops.aten._scaled_dot_product_flash_attention.default(q,k,v,scale=scale)
    nr=(n+127)//128*128
    dot=torch.randn((24,nr),generator=rng,device=dev)
    acc=torch.empty((kernel.splits,24,nr,128),device=dev,dtype=torch.float32)
    out=torch.empty_like(q)
    dq(q,k,v,dy,l,dot,acc,out,n,nr)
    ref=out.clone().view(torch.int16)
    timings={}
    skipped={}
    runs={}
    for compact in (False,True):
        for b,w,s in [(64,4,2),(64,4,3),(64,8,2),(128,8,2),(128,4,2),(32,4,3),(64,4,1),(64,8,3)]:
            name=f"{'dense' if compact else 'prior'}_{b}_{w}_{s}"
            def fn(b=b,w=w,s=s,compact=compact):
                a,c=(k.contiguous(),v.contiguous()) if compact else (k,v)
                dq(q,a,c,dy,l,dot,acc,out,n,nr,b,w,s)
            try:
                out.fill_(float('nan'))
                fn()
                if not torch.equal(ref,out.view(torch.int16)):
                    skipped[name]='mismatch'
                    continue
            except (TritonError,triton.runtime.errors.OutOfResources) as ex:
                skipped[name]=str(ex)[:120]
                continue
            runs[name]=fn
            timings[name]=[]
    start,end=[torch.cuda.Event(enable_timing=True) for _ in range(2)]
    for iteration in range(4):
        for name in (tuple(runs) if iteration%2==0 else reversed(runs)):
            start.record()
            runs[name]()
            end.record()
            end.synchronize()
            timings[name].append(start.elapsed_time(end))
    med={name:median(ts) for name,ts in timings.items()}
    print(torch.cuda.get_device_name(),n,sorted(med.items(),key=lambda x:x[1]),skipped,flush=True)
    return dict(device=torch.cuda.get_device_name(),rows=n,splits=kernel.splits,ms=timings,median_ms=med,skipped=skipped)


if __name__=='__main__':
    import sys
    result=run(32414)
    Path('results',sys.argv[1]+'.json').write_text(json.dumps(result,indent=2)+'\n')
