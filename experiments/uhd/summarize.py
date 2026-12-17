"""Verify recorded runs, accounting for the difference between setup and actual steps."""
import json
import hashlib
from pathlib import Path
import os
from statistics import mean
from compare import validate, require, encoding, STATE
from rs_moss.budget import BLOCKS, ROW_BYTES, FFN_ROW_BYTES

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
RUNS = Path(os.getenv("MOSS_RUNS", "runs")).resolve()


def load(name):
    return json.loads((RESULTS / (name + ".json")).read_text())


def tensor_pair(a, b, name):
    from safetensors import safe_open
    digest = hashlib.sha256()
    paths = [RUNS / folder / name for folder in (a,b)]
    with safe_open(paths[0],framework="numpy") as x, safe_open(paths[1],framework="numpy") as y:
        names = sorted(x.keys())
        require(names and names == sorted(y.keys()), "Missing or renamed tensors")
        for k in names:
            # Read raw slices directly so bf16, signed zeros and subnormals are exact.
            sx, sy = x.get_slice(k), y.get_slice(k)
            fields = sx.get_dtype(), sx.get_shape()
            require(fields == (sy.get_dtype(), sy.get_shape()), "Tensor layout mismatch")
            digest.update(json.dumps([k,*fields]).encode())
    with paths[0].open('rb') as x, paths[1].open('rb') as y:
        def parse(f):
            data = json.loads(f.read(int.from_bytes(f.read(8), 'little')))
            return data, f.tell()
        hx, ox = parse(x)
        hy, oy = parse(y)
        for k in names:
            def read(f,h,o):
                i,j = h[k]['data_offsets']
                f.seek(o+i)
                data = f.read(j-i)
                require(len(data)==j-i and j>i, "Short tensor")
                return data
            p = read(x,hx,ox)
            require(p == read(y,hy,oy), f"Tensor mismatch in {k}")
            digest.update(p)
    return dict(names_and_bytes=len(names), sha256=digest.hexdigest())


def check_packets(r):
    """Check physical placement independently of the trainer's replay counters."""
    mode = r["qkv_mode"]
    ffn = r.get("ffn_layers", [])
    require(mode in ("ram", "vram", "mixed") and r["proj"] == "off"
            and r["extra"] == 0 and r["ffn_up_gate"] == len(ffn), "Mixed projection policies")
    if ffn:
        require(r.get("all_qkv") and ffn == sorted(set(ffn)) and 0 <= ffn[0] <= ffn[-1] < BLOCKS
                and 0 < r["ffn_host_bytes"] <= len(ffn)*r["rows"]*FFN_ROW_BYTES,
                "Invalid FFN packets")
    size = r["rows"] * ROW_BYTES
    records = r["qkv_items"]
    require(len(records) == r["proj_hits"] - len(ffn) == r["qkv_gpu"] + r["qkv_host"],
            "QKV replay mismatch")
    require(len({(i,k) for i,k,_,_ in records}) == len(records), "Duplicate QKV")
    require(all(0 <= i < BLOCKS and k in ("q", "k", "v") and where in ("gpu", "host")
                and 0 < n <= size for i,k,where,n in records), "Invalid QKV packet")
    for k in ("q", "k", "v"):
        require(sum(key == k for _,key,_,_ in records) == r[k], "Wrong QKV key")
    for dest in ("gpu", "host"):
        lengths = [n for _,_,where,n in records if where == dest]
        require(len(lengths) == r["qkv_"+dest] and sum(lengths) == r["qkv_"+dest+"_bytes"],
                "QKV payload mismatch")
    if r.get("all_qkv"):
        require(mode in ("mixed","ram") and r["workspace"] >= 26 and not r.get("prioritize_qk"),
                "Invalid all QKV policy")
    elif r.get("prioritize_qk"):
        require(mode in ("mixed","ram") and r["workspace"] >= 24 and r["v"] == 0,
                "Invalid QK priority policy")
    else:
        require(len({i for i,_,where,_ in records if where == "host"}) == r["qkv_host"],
                "Too many host QKV per layer")
    require(r["qkv_host_bytes"] <= r["a_sent"] and (mode != "vram" or r["qkv_host"] == 0),
            "Unexpected host packet")
    require(r["x_local"] == r["x_hits"] == (0 if mode == "ram" else r["gpu"])
            and r["x_local_bytes"] + r["qkv_gpu_bytes"] <= r["x_local"] * size,
            "Resident budget exceeded")


def summary(a):
    validate(a)
    measured = a['steps'][a['warmup']:]
    result = dict(mean_seconds=a['mean'], measured=[s['seconds'] for s in measured],
                  peak_allocated_MiB=a['peak_MiB'], mode=a["mode"],
                  host_reference=a.get("reference_host",False))
    if a['mode']=='boost':
        hits = a['kernels']
        require(hits.get('split_bwd') == 42 * len(a['steps']), 'Native fallback during audit')
        for row in a['steps']:
            r = row['transfer']
            require(hits.get('verified_' + str(r['rows']), 0) >= 2, 'Sequence was not probed')
            require(r['a_sent']==r['returned']==r['used']<=r['allocated']<=r['host_budget'], 'Page mismatch')
            extra=r.get('extra',0)
            expected = BLOCKS - r['gpu'] + extra + r['flash'] + r.get('qkv_host', 0)
            if 'midpoints' in r:
                require(0 <= r['midpoints'] <= BLOCKS and not r['gpu'] and
                        r['proj'] == 'off' and 'qkv_mode' not in r, 'Invalid split policy')
                expected += r['midpoints']
                require(r['deferred'] == expected, 'Invalid on-demand restore count')
                mid = r.get('payloads', {}).get('midpoint', {})
                require(mid.get('items', 0) == r['midpoints'] and
                        mid.get('raw', 0) == r['midpoints']*r['rows']*ROW_BYTES,
                        'Split payload mismatch')
            oversized=len(r.get('ffn_layers', []))
            require(r['a_calls']==r['unpacked']==r['reloads']==expected+oversized, 'Missing activation')
            if "proj" in r:
                n=r['rows']
                qkv=r['q']+r['k']+r['v']
                ffn=r['ffn_up_gate']
                require(r['proj_hits']==qkv+ffn and 0<=extra<=r['gpu'], 'Projection accounting')
                require(r['proj_bytes']==(qkv*3072+ffn*16384)*2*n, 'Wrong projection size')
                if 'qkv_mode' in r:
                    check_packets(r)
                else:
                    require(r['proj_bytes'] <= extra*ROW_BYTES*n, 'VRAM budget exceeded')
            require(r['a_raw']==r['rows']*(ROW_BYTES*expected+FFN_ROW_BYTES*oversized), 'Bad byte count')
            require(r['a_sent']<=r['a_raw'] and r['w_sent']<=r['w_raw'], 'Payload grew')
            if 'packed' in r:
                require(r['packed'] + r['skipped'] + r['a_fallback']==r['a_calls'], 'Missing payload')
        tx = [row['transfer'] for row in measured]
        result.update(
            rows=[r['rows'] for r in tx],
            split_backward=a['kernels'].get('split_bwd',0),
            inputs_gpu=[r['gpu']-r.get('extra',0) for r in tx],
            flash_saved=[r['flash'] for r in tx],
            packed=[r.get('packed') for r in tx],
            host_limit_GiB=tx[0]['host_budget']/2**30,
            active_host_GiB=mean(r['used'] for r in tx)/2**30,
            activation_bytes_saved_percent=100*(1-sum(r['a_sent'] for r in tx)/sum(r['a_raw'] for r in tx)),
            total_transfer_GiB=mean(r['a_sent']+r['returned']+r['w_sent'] for r in tx)/2**30)
    return result


def pair(left,right):
    a,b=load(left),load(right)
    require(encoding(a)==encoding(b), "Different VAE tiling")
    for k in ('dataset','tile','swap','gpu','seed','torch','torch_cuda','rank','alpha','warmup','original','rng_initial'):
        require(a[k]==b[k],f'{left},{right}: {k} mismatch')
    require(b['mode']=='boost' and len(a['steps'])==len(b['steps']),'Run mismatch')
    for x,y in zip(a['steps'],b['steps'],strict=True):
        for k in ('step','shape','lr','output',*STATE):
            require(x.get(k)==y.get(k),f'{left},{right} step {x["step"]}: {k} mismatch')
    first = None
    if 'first_batch_host' in a and 'first_batch_host' in b:
        first = a['first_batch_host'] == b['first_batch_host']
        require(first, 'RNG at first batch differs')
    return dict(before=left, after=right, gpu=a["gpu"], dataset=a["dataset"], swaps=a['swap'],
                tile_and_overlap_px=encoding(a), host_reference=a.get('reference_host',False),
                warmup=a["warmup"], measured=len(a["steps"])-a["warmup"],
                saved_percent=100*(1-b['mean']/a['mean']),throughput=a['mean']/b['mean'],
                preloop_host_rng_equal=a['host_initial']==b['host_initial'],
                first_batch_host_rng_equal=first,
                initial_parameters_and_torch_rng_equal=True,
                loss_and_norm_matched=len(a['steps']),states_matched=a['warmup']+1,
                final_parameters=tensor_pair(left,right,'verify.safetensors'))


def main():
    cases=[("refcache2","selective2"),("refhost4","selective4"),("tunedraw4","selective4"),
           ("tunedraw4","tunedauto4"),("tunedauto4","selective4")]
    if (RESULTS/"ti_auto4.json").exists():
        cases.append(("ti_raw4","ti_auto4"))
    data=dict(runs={i:summary(load(i)) for i in sorted({j for case in cases for j in case})},
              comparisons=[pair(a,b) for a,b in cases])
    device = load("verify_device")
    pages = load("verify_pages")["checks"]
    require(len(device["packets"]) == 6 and len(device["vae"]) == 3 and len(pages) == 5,
            "Incomplete encoder or transfer tests")
    require(all(p["equal"] for p in device["packets"] + pages), "Byte mismatch")
    require(any(p["random_tail"] and 0 < p["packed"] < p["chunks"] for p in pages),
            "Missing mixed-payload test")
    require(all(p["equal"] and p["stock"]["hash"] == p["last"]["hash"]
                for p in device["vae"]), "Changing the VAE workspace changed the result")
    data["device_checks"] = dict(gpu=device["gpu"], packets=len(device["packets"]),
                                 page_roundtrips=len(pages), vae=device["vae"],
                                 optimized_full_uhd=load("verify_full"))
    for row in data['comparisons']:
        print(row['before'],row['after'],round(row['saved_percent'],3),row['final_parameters']['names_and_bytes'])
    probes=[json.loads((RUNS/key/"init.json").read_text()) for key in ("initstock4","initfast4")]
    data['separate_uhd_rng_diagnostic'] = {k:[r[k] for r in probes] for k in
        ('host_initial','py_initial_index','np_initial_index','first_batch_host')}
    if (RUNS/'mixref/moss_lora.safetensors').exists():
        stats=[json.loads(line) for line in (RUNS/'mixauto/stream.jsonl').read_text().splitlines()]
        require([s['step'] for s in stats]==[1,2,3,4] and [s['codec'] for s in stats]==[True,True,False,False],
                'Missing bucket switch')
        data['mixed'] = dict(saved=tensor_pair('mixref','mixauto','moss_lora.safetensors'),steps=stats)
        print('mixed',data['mixed']['saved'])
    if (RUNS/'mixfinal/moss_lora.safetensors').exists():
        from vae_compare import compare, sha
        checks = compare()
        require(json.loads(json.dumps(checks)) == load('vae'), 'Regenerated tile cache differs')
        for row in checks:
            folder=RUNS/(row['size']+'_tiled')
            cache,=folder.glob(row['scene']+'_*_mosstilev1t1280o192.npz')
            require(sha(cache)==row['tiled'], 'New tile cache differs')
        rerun=[json.loads(line) for line in (RUNS/'mixfinal/stream.jsonl').read_text().splitlines()]
        require(len(rerun)==len(stats), 'Missing optimizer steps')
        for row, prior in zip(rerun,stats,strict=True):
            for k in ('step','rows','codec','flash','gpu','a_sent','returned','packed'):
                require(row[k]==prior[k], 'Bucket replay changed '+k)
        matched=tensor_pair('mixref','mixfinal','moss_lora.safetensors')
        require(matched==data['mixed']['saved'], 'Mixed MOSS save changed')
        data['cache_rerun']=dict(caches=len(checks), steps=rerun, saved=matched)
        print('renamed caches', len(checks), 'mixed retest',matched)
    (ROOT/'comparison.json').write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    main()
