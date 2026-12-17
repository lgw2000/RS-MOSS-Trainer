"""Compare whole MOSS backward paths, including storage and reduction costs."""
import json
import sys
from pathlib import Path
from statistics import median
import torch
from triton.errors import TritonError
from rs_moss.det import Waves, scale


@torch.no_grad()
def run(n,striped=False):
    torch.use_deterministic_algorithms(True)
    torch.utils.deterministic.fill_uninitialized_memory = False
    dev = torch.device('cuda',0)
    kernel = Waves(dev)
    rng = torch.Generator(device=dev).manual_seed(n+472)
    q,k,v,dy=[torch.randn((1,n,24,128),generator=rng,device=dev,dtype=torch.bfloat16).transpose(1,2) for _ in range(4)]
    out,l,*_ = torch.ops.aten._scaled_dot_product_flash_attention.default(q,k,v,scale=scale)
    ref = kernel(q,k,v,dy,out,l)
    configs={'old':None, 'wide':(128,8,2)}
    # The large derivative matrix is temporary, processed a single head at a time.
    for b,m,w,st in [(32,32,4,2)] if striped else [(32,32,4,2),(64,64,4,2),(128,64,8,2),(64,32,4,2)]:
        for tr in [False, True]:
            configs[f'ds_{b}_{m}_{int(tr)}']=(1,b,m,w,st,64,4,3,tr)
    stripes={}
    if striped:
        for width in [4096,8192,11264,16384]:
            for trans in [True,False]:
                key=f'strip_{width}_{int(trans)}'
                configs[key]=(1,32,32,4,2,64,4,3,trans)
                stripes[key]=width
    timings={}
    skipped={}
    peaks={}
    for key,config in configs.items():
        kernel.config=config
        kernel.stripe=stripes.get(key,0)
        torch.cuda.reset_peak_memory_stats()
        base=torch.cuda.memory_allocated()
        try:
            value=kernel(q,k,v,dy,out,l)
            peaks[key]=(torch.cuda.max_memory_allocated()-base)/2**20
            equal=[torch.equal(a.view(torch.int16),b.view(torch.int16)) for a,b in zip(ref,value)]
            del value
            if not all(equal):
                skipped[key]=equal
                continue
        except (TritonError,torch.cuda.OutOfMemoryError) as exc:
            skipped[key]=str(exc)[:150]
            continue
        timings[key]=[]
        print('verified',key,round(peaks[key]),flush=True)
    start,end=[torch.cuda.Event(enable_timing=True) for _ in range(2)]
    for i in range(4):
        for key in (tuple(timings) if i%2==0 else reversed(timings)):
            kernel.config=configs[key]
            kernel.stripe=stripes.get(key,0)
            start.record()
            value=kernel(q,k,v,dy,out,l)
            end.record()
            end.synchronize()
            timings[key].append(start.elapsed_time(end))
            del value
    med={name:median(ts) for name,ts in timings.items()}
    print(torch.cuda.get_device_name(),n,sorted(med.items(),key=lambda x:x[1]),skipped,flush=True)
    return dict(device=torch.cuda.get_device_name(),rows=n,splits=kernel.splits,ms=timings,
                median_ms=med,extra_MiB=peaks,skipped=skipped,configs=configs,stripes=stripes)


if __name__=='__main__':
    result=run(32414,'--strip' in sys.argv)
    Path('results',sys.argv[1]+'.json').write_text(json.dumps(result,indent=2)+'\n')
