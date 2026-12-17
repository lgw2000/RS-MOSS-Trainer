"""No dataset required. Byte parity, raw fallback, and consumer timings."""
import json
from dataclasses import replace
from statistics import median
from pathlib import Path
import sys

import torch
from rs_moss import packets
from rs_moss.ops.qk_decode import decode_rotary
from rs_moss.ops import fused_norm
from verify_qk_kernel import check


def rejects(error, fn):
    try:
        fn()
    except error:
        return
    raise AssertionError('expected ' + error.__name__)


def test_bits():
    # Every bit pattern occurs once as a regular code, and also as the first
    # word of a tile with a high exponent, forcing low exponents into escapes.
    bits = torch.arange(65536, device="cuda", dtype=torch.int32).short()
    forced = torch.full((65536,128), -1, device="cuda", dtype=torch.int16)
    forced[:,0] = bits
    hostile = torch.zeros(1024, device='cuda', dtype=torch.int16)
    hostile[::128] = -1
    cases = [bits, forced.flatten(), hostile, bits[:128], bits[:384],
             torch.zeros_like(bits), forced[:1].flatten()]
    results = []
    enc = packets.encoder(forced.nbytes, bits.device, 'tile128')
    for i,src in enumerate(cases):
        x = src.view(torch.bfloat16)
        ready = enc.start(x)
        rejects(RuntimeError, lambda: enc.start(x))
        pkt, meta = enc.finish(x, ready)
        rejects(RuntimeError, lambda: enc.finish(x, ready))
        if (meta is None) != (i == 2):
            raise AssertionError("incorrect fallback")
        out = torch.empty_like(x)
        packets.restore(pkt, meta, out)
        check(x, out, 'roundtrip')
        if meta is not None:
            rejects(ValueError, lambda: packets.restore(pkt[:-1], meta, out))
            rejects(ValueError, lambda: packets.restore(pkt, replace(meta, words=128+meta.words), out))
        results.append([x.numel(),pkt.nbytes,meta is None])
    rejects(ValueError,lambda: enc.start(x[:-1]))
    return results


def trial(rows, name):
    rng = torch.Generator(device="cuda").manual_seed(4381)
    def rand(*dims):
        return torch.randn(*dims, device="cuda", dtype=torch.bfloat16, generator=rng)
    x, d = rand(2,1,rows,3072).unbind()
    w, rope = rand(128), rand(1,rows,128)
    enc = packets.encoder(x.nbytes, x.device, name)
    added = torch.empty_like(x)
    def separate():
        ready = enc.start(x)
        torch.add(x,d,out=added)
        return enc.finish(x,ready)
    def fused():
        return enc.finish(x,enc.start(x,(d,added)))
    src, layout = separate()
    if layout is None:
        raise AssertionError("expected compression")
    pkt = src.clone()
    ref = x+d
    y = ref.view(1,-1,24,128)
    inv = torch.empty(y.numel()//128, device="cuda", dtype=torch.float32)
    rotated = fused_norm._launch(y,w,inv,None,1.e-6,r=rope)
    for want, got in zip((y,inv,rotated), decode_rotary(pkt,layout,d,w,rope),strict=True):
        check(want,got,'QK fused')
    def unpack_add():
        packets.restore(pkt, layout, added)
        added.add_(d)
    def inline():
        packets.restore(pkt,layout,added,delta=d)
    methods = [separate,unpack_add]
    if name=='tile128':
        data,meta=fused()
        check(added,ref,'packed addition')
        packets.restore(data,meta,added)
        check(x,added,'fused payload')
        inline()
        check(added,ref,'V replay')
        methods += [fused,inline]
    timing={f.__name__:[] for f in methods}
    for i in range(14):
        for fn in (methods if i%2 else methods[::-1]):
            a,b=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
            a.record()
            fn()
            b.record()
            b.synchronize()
            if i>=4:
                timing[fn.__name__].append(a.elapsed_time(b))
    return dict(codec=name,rows=rows,size=pkt.nbytes,raw=x.nbytes,
                ms={k:median(v) for k,v in timing.items()},samples_ms=timing)


@torch.no_grad()
def main():
    torch.use_deterministic_algorithms(True)
    torch.utils.deterministic.fill_uninitialized_memory=False
    result = dict(gpu=torch.cuda.get_device_name(),bits=test_bits(),runs=[])
    print(result)
    for name in ('planes','tile128'):
        t=trial(32414,name)
        print(name, t['size'],t['ms'])
        result['runs'].append(t)
    Path(sys.argv[1]).write_text(json.dumps(result,indent=2)+'\n')


if __name__ == '__main__':
    main()
