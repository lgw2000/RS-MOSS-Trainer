"""Exercise consecutive async host packets, raw fallback, and buffer reuse."""
import json
import os
import sys
from collections import Counter
from pathlib import Path

import torch
from rs_moss.pages import Pages
from rs_moss.ops.qk_encode import Rotary
from rs_moss.ops import fused_norm
from rs_moss.qk_replay import _consume
from rs_moss.packets import restore
from verify_qk_kernel import check


@torch.no_grad()
def exercise():
    dev = torch.device('cuda:0')
    gen = torch.Generator(device=dev).manual_seed(7601)
    def rand(*shape):
        return torch.randn(shape, device=dev, generator=gen, dtype=torch.bfloat16)

    store = Pages(dev, Counter(), 'host')
    assert store.pipeline and store.rotary_pack and store.all_qkv
    results = []
    try:
        for n in (1024, 4097, 2047):
            x = rand(1, n, 3072)
            store.row = dict(route='b', a_raw=0, a_sent=0, a_calls=0, a_fallback=0,
                             returned=0, unpacked=0)
            store.begin(x)
            assert store.host_blocks == 42
            w, rope = rand(128), rand(1,n,128)
            before = {store.enc.data.data_ptr(), store.backbuf.data_ptr()}
            expected = {}
            for i in range(3):
                store.groups[i] = []
                store.saved_x = False
                t = rand(1,n,3072)
                a = store.pack(i,t.data_ptr(),t)
                expected[i, 'x'] = a, t.clone()
                for key in 'qkv':
                    base, delta = rand(2,n,3072).unbind()
                    if i == 1 and key != 'k':
                        base.zero_()
                        base[:,::128] = 1.
                    delta = delta.unsqueeze(0)
                    added = base + delta
                    if key in 'qk':
                        add = Rotary(delta,w,rope)
                    else:
                        add = (delta,torch.empty_like(delta))
                    assert store.keep_projection(i, key, base)
                    ticket = store.pack(i,0,base,add)
                    ticket.direct = True
                    store.direct[i,key] = ticket
                    expected[i,key] = base.clone(), add, added
                store.flush()
                store.row['flash'] += 1
            store.main.wait_event(store.held[0])
            store.held = None
            assert before == {store.enc.data.data_ptr(), store.backbuf.data_ptr()}
            assert store.row['swaps'] == 12 and store.row['a_fallback'] == 2
            for i in reversed(range(3)):
                store.next = i
                store.fetch(i)
                store.groups.pop(i)
                for key in 'vkq':
                    data, layout = _consume(store,i,key)
                    src, add, added = expected[i,key]
                    buf = torch.empty_like(src)
                    if layout is None:
                        buf = data
                    else:
                        restore(data,layout,buf)
                    check(src,buf,'payload')
                    if key == 'v':
                        check(added,add[1],'added V')
                    else:
                        raw, inv, out = add.result
                        check(raw.view_as(added),added,'added QK')
                        ref_inv = torch.empty_like(inv)
                        ref = fused_norm._launch(raw, w, ref_inv, None, 1.e-6, r=rope)
                        check(ref_inv,inv,'inverse RMS')
                        check(ref,out,'rotary')
                a, src = expected[i,'x']
                check(store.unpack(a),src,'block input')
            store.check_cycle()
            results.append(dict(rows=n,swaps=store.row['swaps'],raw=store.row['a_fallback'],exact=True))
    finally:
        store.close()
    return results


if __name__=='__main__':
    if not __debug__ or torch.cuda.device_count()!=1:
        raise RuntimeError('one GPU and assertions required')
    torch.use_deterministic_algorithms(True)
    os.environ.update(MOSS_CODEC='tile128', MOSS_KEEP='0', MOSS_QKV='ram', MOSS_ALL_QKV='1',
                      MOSS_FUSE_QK='1', MOSS_PIPELINE='1', MOSS_PACK_ROTARY='1')
    result = dict(gpu=torch.cuda.get_device_name(), runs=exercise())
    print(result)
    Path(sys.argv[1]).write_text(json.dumps(result, indent=2)+'\n')
