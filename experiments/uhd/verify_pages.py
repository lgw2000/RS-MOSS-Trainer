"""Round-trip real CUDA storage, without building a full attention matrix."""
import json
from pathlib import Path
import torch
from rs_moss.pages import Pages
from rs_moss.budget import MiB
from rs_moss.planes import raw


@torch.no_grad()
def trial(rows, route, random_tail=False, transpose=False):
    dev = torch.device("cuda:0")
    rng = torch.Generator(device=dev).manual_seed(897)
    x = torch.randn((1, rows, 3072), device=dev, dtype=torch.bfloat16, generator=rng)
    if random_tail:
        x.view(torch.int16).view(-1)[128*MiB:].random_(-32768,32768,generator=rng)
    store = Pages(dev, {}, 'host')
    # Budget the whole model, allocate only the pages consumed by this test.
    store.cap = 24 << 30
    store.resident = 0
    store.row = dict(route=route,a_raw=0,a_sent=0,a_calls=0,a_fallback=0,returned=0,unpacked=0)
    try:
        store.begin(x)
        store.groups[0] = []
        store.saved_x = False
        value = x.view(1,rows,24,128).transpose(1,2) if transpose else x
        store.flash_ptr = value.data_ptr() if transpose else None
        ticket = store.pack(0, 0 if transpose else value.data_ptr(), value)
        store.flush()
        store.main.wait_event(store.held[0])
        store.held = None
        store.fetch(0)
        store.groups.pop(0)
        result = store.unpack(ticket)
        store.check_cycle()
        assert result.stride()==value.stride() and result.shape==value.shape
        assert torch.equal(raw(result.transpose(1,2) if transpose else result), raw(x))
        row=store.row
        if route=='r':
            assert row["a_sent"]==x.nbytes and row["skipped"]==1
        else:
            assert row["chunks"]==(x.nbytes+256*MiB-1)//(256*MiB)
            assert row["compressed_chunks"]==row["chunks"]-int(random_tail)
            assert row["a_sent"]<x.nbytes
        return dict(rows=rows,route=route,transposed=transpose,random_tail=random_tail,
                    bytes=x.nbytes,sent=row["a_sent"],chunks=row["chunks"],
                    packed=row["compressed_chunks"],pages=len(store.pages),equal=True)
    finally:
        store.close()


if __name__=="__main__":
    assert torch.cuda.device_count()==1
    torch.use_deterministic_algorithms(True)
    results = [trial(32415,'a'),trial(43691,'a'),trial(65537,'a',True,True),
               trial(65537,'a'),trial(65537,'r',False,True)]
    print(results)
    Path('results/verify_pages.json').write_text(json.dumps(
        dict(gpu=torch.cuda.get_device_name(),checks=results),indent=2))
