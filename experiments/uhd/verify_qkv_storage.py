"""GPU packet tests for mixed placement. No weights, captions or training data."""
from collections import Counter
import json
import torch

from rs_moss.budget import BLOCKS, PAGE
from rs_moss.pages import Pages, Ticket
from rs_moss.qkv import LocalPacket
from rs_moss.planes import raw


@torch.no_grad()
def trial(rows, pattern, *, direct=False):
    dev = torch.device('cuda:0')
    store = Pages(dev, Counter(), 'host')
    store.qkv_mode = 'mixed'
    store.fuse_qk = direct
    store.cap = 16 << 30
    store.row = dict(route='auto', a_raw=0, a_calls=0, a_sent=0, a_fallback=0,
                     returned=0, unpacked=0)
    rand = torch.Generator(device=dev).manual_seed(596)
    x = torch.ones((1, rows, 3072), dtype=torch.bfloat16, device=dev)
    i = BLOCKS - 2 if direct else BLOCKS - 1
    try:
        store.begin(x)
        # Phase 1 mod 3 admits K in RAM, phase 2 admits V. Use credit
        # from four previous/resident inputs for the first (local) Q.
        assert store.gpu >= BLOCKS - i + 3
        xs = []
        for j in range(i-3, i+1):
            store.saved_x = False
            x.fill_(j)
            xs.append(store.pack(j, x.data_ptr(), x))
        store.groups[i] = []
        store.row['flash'] = i
        payloads = []
        for key in ('q','k' if direct else 'v'):
            t = torch.randn((rows,3072), device=dev, dtype=torch.bfloat16, generator=rand)
            if pattern == 'raw':
                t.view(torch.int16).random_(-32768,32768,generator=rand)
            elif pattern == 'tail':
                t.view(torch.int16).view(-1)[PAGE//2:].random_(-32768,32768,generator=rand)
            else:
                # Signed zeros, subnormals and all NaN payloads in escape positions.
                t.view(torch.int16).view(-1,256)[:65536,0] = torch.arange(
                    -32768,32768, device=dev,dtype=torch.int32).short()
            assert store.keep_projection(i, key, t)
            ticket = store.pack(i, 0, t)
            if direct:
                if isinstance(ticket, Ticket):
                    ticket.direct = True
                store.direct[i,key] = ticket
            payloads.append((ticket, t.clone()))
            store.flush()
            if store.held:
                store.main.wait_event(store.held[0])
                store.held = None
            # No packet is allowed to retain a view of t or encoder scratch.
            t.zero_()
            store.enc.data.zero_()
        local, host = [p for p,_ in payloads]
        assert isinstance(local, LocalPacket) and isinstance(host, Ticket)
        pieces = [c.layout is not None for c in local.pieces]
        assert pieces == [c.layout is not None for c in host.chunks]
        assert pieces == {'raw':[False], 'tail':[True,False], 'words':[True]}[pattern]
        store.row.update(used=store.cursor, allocated=len(store.pages)*PAGE)
        store.next = i
        store.fetch(i)
        store.groups.pop(i)
        for ticket, original in reversed(payloads):
            if direct:
                from rs_moss.qk_replay import _consume
                from rs_moss.packets import restore
                key = ticket.key if isinstance(ticket, LocalPacket) else ticket.projection
                data, layout = _consume(store, i, key)
                if pattern == 'words':
                    assert data.dtype == torch.uint8 and layout is not None
                    rebuilt = torch.empty_like(original)
                    restore(data,layout,rebuilt)
                else:
                    assert data.dtype == torch.bfloat16 and layout is None
                    rebuilt = data
            else:
                rebuilt = store.unpack(ticket)
            assert rebuilt.shape == original.shape and rebuilt.stride() == original.stride()
            assert torch.equal(raw(rebuilt), raw(original))
            try:
                store.unpack(ticket)
            except RuntimeError:
                pass
            else:
                raise AssertionError('duplicate replay accepted')
        for ticket in reversed(xs):
            store.next = ticket.seq
            assert torch.equal(store.unpack(ticket), x.fill_(ticket.seq))
        store.next = 0
        store.check_cycle()
        assert store.row['qkv_raw_fallback'] == 2*int(pattern != 'words')
        if direct:
            assert store.row['direct_host'] == store.row['direct_gpu'] == int(pattern == 'words')
            assert store.row['direct_fallback'] == 2*int(pattern != 'words')
        return dict(rows=rows, pattern=pattern, compressed_chunks=pieces, direct=direct,
                    raw_each=x.nbytes, gpu=store.row['qkv_gpu_bytes'],
                    host=store.row['qkv_host_bytes'], exact=True, duplicate_rejected=True)
    finally:
        store.close()


if __name__ == '__main__':
    if not __debug__ or torch.cuda.device_count()!=1:
        raise RuntimeError('requires assertions enabled and exactly one visible GPU')
    torch.use_deterministic_algorithms(True)
    checks = [trial(32414, 'words'), trial(43691, 'tail'), trial(32415, 'raw')]
    print(json.dumps(dict(gpu=torch.cuda.get_device_name(), checks=checks)))
