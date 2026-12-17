"""CUDA safety checks for the experimental direct GEMM and row dispatch."""
import json
import os
from types import SimpleNamespace

import torch

from rs_packets.gemm import Projection, Weight
from rs_packets.tile128 import restore
from rs_moss.ops.row_encode import prepare


def check(ok, why):
    if not ok:
        raise AssertionError(why)


def equal(a, b):
    return a.shape == b.shape and torch.equal(a.view(torch.int16), b.view(torch.int16))


@torch.no_grad()
def main():
    if os.environ.get("CUBLAS_WORKSPACE_CONFIG") != ":4096:8" or torch.cuda.device_count() != 1:
        raise RuntimeError("select one GPU and a deterministic cuBLAS workspace")
    torch.use_deterministic_algorithms(True)
    device = torch.device("cuda", 0)
    opt = dict(device=device, dtype=torch.bfloat16)
    # A submatrix with a final escape in an odd-sized packet. No slack byte.
    w = torch.ones((256, 128), **opt)
    w[-1, -1] = 0
    p = Weight.pack(w)
    exact = p.data.clone()
    check(p.layout.exceptions == 1 and exact.untyped_storage().nbytes() == exact.numel(),
          'expected an unpadded packet with one escape')
    sub = Weight(exact, p.layout, 128, 128, 128*128)
    op = Projection(129, sub, spec=(128,64,8,1))
    check(op.tail_copy is not None, 'unpaired final byte not protected')
    gen = torch.Generator(device=device).manual_seed(708)
    x = torch.randint(-4,5,(129,128),generator=gen,device=device).bfloat16()
    delta = torch.full_like(x,0.125)
    base = x @ w[128:].t()
    data, desc, out = op.run(x,delta)
    check(desc is not None and equal(out,base+delta), 'wrong live submatrix sum')
    restored = torch.empty_like(x)
    restore(data,desc,restored)
    check(equal(restored,base), 'wrong restored submatrix')
    # Only the last column is nonzero, so a tile needs 127 escapes.
    x.zero_()
    x[:,0], x[:,-1] = 1, -1
    base = x @ w[128:].t()
    for mode, kw in [('direct', dict(spec=(128,64,8,1))),
                     ('once', dict(spec=(128,64,8,1))),
                     ('rows', dict(width=128, overlap=True)), ('panel', {})]:
        plan = Projection(129,sub,mode=mode,**kw)
        data, desc, out = plan.run(x,delta)
        check(desc is None and equal(data.view(torch.bfloat16).view_as(x),base)
              and equal(out,base+delta), 'invalid dense fallback for '+mode)

    # An intentionally different reference must reject this signature and
    # remember the rejection without rerunning the full GEMM on every call.
    store = SimpleNamespace(projection_rows=128, row_tests={}, row={'row_rejected':0},
                            main=torch.cuda.current_stream(), encode_stream=torch.cuda.Stream())
    y = torch.zeros((1,257,3072), **opt)
    weight = torch.zeros((3072,3072), **opt)
    count = []
    def bad_ref(inp):
        count.append(1)
        return torch.ones_like(inp)
    for _ in range(2):
        check(prepare(store,y,weight,bad_ref) is None, 'accepted a nonidentical projection')
    check(len(count)==1 and store.row['row_rejected']==2, 'rejection cache')
    print(json.dumps(dict(gpu=torch.cuda.get_device_name(), odd_tail=True, offset=True,
                          partial_block=True, dense_retries=4, rejected=2, signatures=len(count))))


if __name__ == '__main__':
    main()
