"""Bitwise kernel test and interleaved microbenchmark. No model or dataset."""
import json
from statistics import median
import torch
from rs_moss.planes import Encoder, restore
from rs_moss.ops import fused_norm as norm
from rs_moss.ops.qk_decode import decode_rotary


def check(a, b, name):
    if a.dtype != b.dtype or a.shape != b.shape or not torch.equal(a.view(torch.uint8), b.view(torch.uint8)):
        raise AssertionError((name, (a.view(torch.uint8)!=b.view(torch.uint8)).sum().item()))


@torch.no_grad()
def trial(rows, pattern):
    gen = torch.Generator(device='cuda').manual_seed(426)
    def sample(*shape):
        return torch.randn(*shape, device='cuda', generator=gen, dtype=torch.bfloat16)
    x, d = sample(2, 1, rows, 3072).unbind()
    weight = sample(128)
    rope = sample(1,rows,128)
    if pattern == 'alternating':
        x.fill_(1)
        x.view(-1,256)[:,1::3] = -0.
        x.view(-1,256)[:,31::32] = -1.e-10
    if pattern == 'zeros':
        x.zero_()
        d.fill_(-0.)
        x[...,0::2] = -0.
    enc = Encoder(x.nbytes, x.device)
    packet, layout = enc.finish(x, enc.start(x))
    assert layout is not None
    def ref():
        raw = torch.empty_like(x)
        restore(packet,layout,raw)
        a = (raw+d).view(1,rows,24,128)
        inv = x.new_empty(rows*24, dtype=torch.float32)
        return a, inv, norm._launch(a,weight,inv,None,1.e-6,r=rope)
    def fused():
        return decode_rotary(packet,layout,d,weight,rope)
    a, b = ref(), fused()
    for i,z in enumerate(('x','inv','y')):
        check(a[i],b[i],z)
    grad = sample(*a[-1].shape)
    def backward(t):
        return norm._launch(t[0],weight,t[1],grad,1.e-6,r=rope)
    check(backward(a),backward(b),'dx')
    del a,b,grad
    out = dict(rows=rows,pattern=pattern,raw=x.nbytes,stored=packet.numel(),exact=True)
    if rows > 30000:
        timings = {f.__name__:[] for f in (ref,fused)}
        for i in range(12):
            for f in ((ref,fused) if i%2==0 else (fused,ref)):
                start,end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
                start.record()
                f()
                end.record()
                end.synchronize()
                if i>=2:
                    timings[f.__name__].append(start.elapsed_time(end))
        out['ms'] = timings
        out['medians_ms'] = {k:median(v) for k,v in timings.items()}
    return out

if __name__=='__main__':
    assert torch.cuda.device_count()==1
    torch.use_deterministic_algorithms(True)
    torch.utils.deterministic.fill_uninitialized_memory=False
    trials = [trial(r,p) for r,p in [(1,'zeros'),(97,'alternating'),(133,'rand'),(32414,'rand'),(32415,'rand')]]
    print(json.dumps(dict(gpu=torch.cuda.get_device_name(),trials=trials)))
