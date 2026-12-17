"""Probe packed-BF16 projection plans on MOSS weights with synthetic activations."""
import argparse
import json
import os
from pathlib import Path
from statistics import median
from time import perf_counter

import torch
import triton
from safetensors import safe_open

from rs_packets.gemm import Projection, Weight
from rs_packets.tile128 import Encoder, restore
from rs_packets.planes import raw

MODEL = str(Path(os.getenv("MOSS_MODELS", "models")) / "diffusion_models/moss_image_base_bf16.safetensors")


def wrong(a,b):
    if a.shape != b.shape or a.dtype != b.dtype:
        raise ValueError("wrong shape or dtype")
    return (a.view(torch.int16) != b.view(torch.int16)).count_nonzero().item()


def variants():
    yield 'full', dict(mode='panel')
    yield 'once_128_64_8_1', dict(mode='once', spec=(128,64,8,1))
    yield 'reuse', dict(mode='rows')
    for rows in (16384,12288,8192,6144,4096,3072,2048):
        yield f'rows{rows}', dict(mode='rows',width=rows,overlap=True)
    for width in (1536,1024,768,512):
        for overlap in (False,True):
            yield f'panel{width}'+('_async' if overlap else ''), dict(mode='panel',width=width,overlap=overlap)
    for bm,bk,nw,ns in ((32,32,4,1),(64,32,4,1),(64,32,8,1),(128,32,8,1),
                        (32,32,4,2),(64,32,4,2),(64,16,4,2),(128,16,8,2),
                        (64,64,4,1),(128,64,8,1)):
        spec = (bm,bk,nw,ns)
        yield 'direct_'+'_'.join(map(str,spec)), dict(spec=spec)


@torch.no_grad()
def trial(m, layer, key, args):
    print('M,layer,key',m,layer,key,flush=True)
    n = 3072
    gen = torch.Generator(device="cuda").manual_seed(731+m)
    def rand():
        return torch.randn((m,n),device='cuda',dtype=torch.bfloat16,generator=gen)
    x, d = rand(), rand().mul_(.01)
    with safe_open(args.model, 'pt') as f:
        name = f'layers.{layer}.proj.qkv.weight'
        w = f.get_tensor(name).chunk(3)['qkv'.index(key)].cuda()
    packed = Weight.pack(w)
    ref = torch.mm(x,w.t())
    want = ref+d
    restored = torch.empty_like(ref)
    test_w = torch.empty_like(w)
    restore(packed.data,packed.layout,test_w)
    assert wrong(test_w,w)==0
    del test_w
    enc = Encoder(ref.nbytes, x.device)
    p, layout = enc.finish(ref, enc.start(ref))
    assert layout is not None
    rec = dict(m=m,n=n,k=n,layer=layer,key=key,raw_weight=w.nbytes,weight=packed.data.numel(),
               raw_base=ref.nbytes,packet=p.numel(),words=m*n,results={})
    del p, enc
    runs = rec['results']
    plans = {}
    for label,opts in variants():
        if args.plans and label not in args.plans:
            continue
        try:
            op = Projection(m,packed,**opts)
            p, l, y = op.run(x,d)
            if l is None:
                raise RuntimeError('unexpected raw fallback')
            restore(p,l,restored)
            bad, live = wrong(ref, restored),wrong(want,y)
            info=dict(wrong_base=bad,wrong_out=live,packet=p.numel(),workspace=op.workspace)
            if not bad and not live and l == layout:
                plans[label] = op
                info.update(samples=[],wall_ms=[])
            runs[label] = info
            print(label,'errors',bad,live,flush=True)
            del op, p, y
        except triton.runtime.errors.OutOfResources as err:
            runs[label] = dict(unsupported=str(err))
            print(label,'resource limit')
    if 'full' not in plans:
        raise RuntimeError('dense control failed')
    del w
    for i in range(args.repeats+args.warmup):
        names=list(plans)
        if i % 2:
            names.reverse()
        for label in names:
            a,b = (torch.cuda.Event(enable_timing=True) for _ in range(2))
            t=perf_counter()
            a.record()
            p,l,y=plans[label].run(x,d)
            b.record()
            b.synchronize()
            elapsed=(perf_counter()-t)*1000
            if i>=args.warmup:
                runs[label]['samples'].append(a.elapsed_time(b))
                runs[label]['wall_ms'].append(elapsed)
            if l != layout:
                raise RuntimeError('unstable packet length')
    for label,op in plans.items():
        p,l,y=op.run(x,d)
        restore(p,l,restored)
        assert wrong(ref,restored)==wrong(want,y)==0
        r = runs[label]
        r['median_ms']=median(r['samples'])
        r['median_wall_ms']=median(r['wall_ms'])
        print(label,round(r['median_ms'],3),round(r['median_wall_ms'],3),flush=True)
    return rec


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('path',type=Path)
    parser.add_argument('--model',default=MODEL)
    parser.add_argument('--cases',nargs='+',default=['32414:18:q'])
    parser.add_argument('--plans',nargs='+',choices=dict(variants()))
    parser.add_argument('--warmup',type=int,default=3)
    parser.add_argument('--repeats',type=int,default=10)
    args=parser.parse_args()
    if not __debug__ or torch.cuda.device_count()!=1 or os.getenv('CUBLAS_WORKSPACE_CONFIG')!=':4096:8':
        raise RuntimeError("need one GPU, Python assertions and deterministic cuBLAS workspace")
    torch.use_deterministic_algorithms(True)
    torch.utils.deterministic.fill_uninitialized_memory=False
    info=dict(gpu=torch.cuda.get_device_name(),torch=torch.__version__,triton=triton.__version__,
              model=Path(args.model).name,warmup=args.warmup,repeats=args.repeats,cases=[])
    for case in args.cases:
        m,layer,key = case.split(':')
        info['cases'].append(trial(int(m),int(layer),key,args))
        args.path.write_text(json.dumps(info,indent=2)+'\n')


if __name__=='__main__':
    main()
