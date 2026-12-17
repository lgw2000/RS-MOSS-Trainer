"""Audit MOSS UHD QKV runs, with device-only codec timings kept separate."""
import argparse
import json
import math
from statistics import mean, median
from compare import STATE, require
from summarize import load, pair, summary, ROOT
from rs_moss.budget import BLOCKS, ROW_BYTES, MiB

GIB = 1 << 30
MODES = ("ref", "vram", "ram", "mixed")
KEYS = ("q", "k", "v")


def audit_probe(p, ref):
    """One instrumented update. The audit enters with zero warm-up steps."""
    for field in ("gpu", "dataset", "tile", "overlap", "torch", "torch_cuda", "original",
                  "seed", "rank", "alpha", "optimizer", "swap", "rng_initial", "first_batch_host"):
        require(p[field] == ref[field], "Probe configuration differs: " + field)
    require(len(p["steps"]) == 1 and p["deterministic"] and p["mode"] == "boost",
            "Expected a single deterministic probe update")
    first = p["steps"][0]
    for key in ("shape", "step", "output", "lr", *STATE):
        require(first[key] == ref["steps"][0][key], "Probe changed " + key)
    tx = first["transfer"]
    data = tx["qkv_probe"]
    require(tx["rows"] == ref["steps"][0]["transfer"]["rows"] and tx["proj_hits"] == 0
            and tx["flash"] == BLOCKS, "Probe changed the baseline route")
    size = tx["rows"] * ROW_BYTES
    expected = {(i, k) for i in range(BLOCKS) for k in KEYS}
    require(len(data) == len(expected) and {(r["layer"], r["key"]) for r in data} == expected,
            "Missing or duplicate projections")
    for r in data:
        require(r["checked"] is True and r["raw"] == size and 0 < r["packed"] <= size,
                "Invalid lossless probe record")
        times = r.get("ms", [])
        require(len(times) == (3 if r["layer"] in (0,20,41) else 0)
                and all(len(t) == 3 and all(math.isfinite(x) and x > 0 for x in t) for t in times),
                "Missing or invalid microbenchmark")
    out = {}
    for key in (*KEYS, "all"):
        entries = [r for r in data if key == "all" or key == r["key"]]
        a, b = [sum(r[k] for r in entries) for k in ("raw", "packed")]
        times = [t for r in entries for t in r.get("ms", [])]
        enc, dec, gemm = map(median, zip(*times))
        out[key] = dict(checked=len(entries), raw_bytes=a, packed_bytes=b,
                        saved_percent=100*(1-b/a), timing_samples=len(times),
                        encode_ms=enc, decode_ms=dec, gemm_ms=gemm,
                        encode_decode_ms=median(x+y for x,y,_ in times))
    return out, {(r["layer"], r["key"]): r["packed"] for r in data}


def check_mode(d, name, kernel, ref, sizes=None):
    result = summary(d)
    require(d["dataset"]=="uhd_tiled" and d["warmup"]==1 and len(d["steps"])==3
            and d["swap"]==40 and d["mode"]=="boost" and not d["native_backward"],
            "Expected three UHD boost updates")
    require(d["kernels"][kernel+"_bwd"] == BLOCKS*3, "Unexpected backward path")
    for j,step in enumerate(d["steps"]):
        t = step["transfer"]
        base = ref["steps"][j]["transfer"]
        require(step["shape"] == [270, 480] and t["flash"]==BLOCKS
                and t["limit"]==13600*MiB and t["host_budget"]==10*GIB
                and t["route"]=="auto" and t["proj"]=="off" and t["reuse"],
                "UHD settings changed")
        for k in ("gpu", "workspace", "rows", "w_sent", "w_calls", "w_raw"):
            require(t[k]==base[k], "Different workload: "+k)
        if name == "ref":
            require(t["proj_hits"]==0 and "qkv_mode" not in t, "Unexpected QKV in reference")
            continue
        require(t["qkv_mode"]==name and t["qkv_raw_fallback"]==0 and t["x_fallback"]==0,
                "Wrong route or raw fallback")
        for dst,enabled in (("gpu",name!="ram"),("host",name!="vram")):
            require((t["qkv_"+dst]>0)==enabled, "Route not exercised: "+dst)
        if j==0 and sizes is not None:
            for i,key,_,n in t["qkv_items"]:
                require(n==sizes[i,key], "Stored projection length differs from codec probe")
    tx=[s["transfer"] for s in d["steps"][d["warmup"]:]]
    def avg(k):
        return mean(r.get(k,0) for r in tx)
    raw=avg("proj_bytes")
    packed=avg("qkv_gpu_bytes")+avg("qkv_host_bytes")
    result.update(qkv_hits=[r["proj_hits"] for r in tx], gpu_hits=avg("qkv_gpu"),
                  host_hits=avg("qkv_host"), reused_percent=100*avg("proj_hits")/(BLOCKS*3),
                  saved_qkv_GiB=(raw-packed)/GIB, raw_qkv_GiB=raw/GIB, stored_qkv_GiB=packed/GIB,
                  packed_gpu_GiB=avg("qkv_gpu_bytes")/GIB, packed_host_GiB=avg("qkv_host_bytes")/GIB,
                  stored_saving_percent=100*(1-packed/raw) if raw else None,
                  extra_local_encodes=avg("x_local"), local_input_GiB=avg("x_local_bytes")/GIB,
                  avg_encodes=avg("packed")+avg("x_local")+avg("qkv_gpu"),
                  first_seconds=d["steps"][0]["seconds"],
                  including_first_seconds=d["steps"][0]["seconds"]+d["loop_seconds"])
    return result


def device(index, prefix="qzip_"):
    def label(mode):
        return prefix+mode+str(index)
    ref = load(label("ref"))
    kernel=ref["kernels"]["selected_"+str(ref["steps"][0]["transfer"]["rows"])]
    probe,sizes = audit_probe(load(label("probe")),ref)
    runs={}
    for name in MODES:
        d=load(label(name))
        cur=check_mode(d,name,kernel,ref,sizes)
        if name!="ref":
            matched=pair(label("ref"),label(name))
            require(matched["first_batch_host_rng_equal"] and matched["loss_and_norm_matched"]==3
                    and matched["states_matched"]==2
                    and matched["final_parameters"]["names_and_bytes"]==504, "Incomplete verification")
            cur["comparison"]=matched
        cur["time_change_percent"]=100*(d["mean"]/ref["mean"]-1)
        runs[name]=cur
    return dict(gpu=ref["gpu"],backward=kernel,probe=probe,runs=runs)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device",type=int,choices=(0,1),help="Print one GPU without writing the complete report")
    parser.add_argument("--prefix",default="qzip_")
    args=parser.parse_args()
    devices=[device(i,args.prefix) for i in ((0,1) if args.device is None else (args.device,))]
    for d in devices:
        print(d["gpu"],d["backward"],d["probe"]["all"])
        for k,r in d["runs"].items():
            print(k,*[round(r[f],4) for f in ("mean_seconds","time_change_percent","total_transfer_GiB",
                "peak_allocated_MiB","avg_encodes","gpu_hits","host_hits","stored_qkv_GiB",
                "raw_qkv_GiB","including_first_seconds")])
    if args.device is None:
        (ROOT/"qkv.json").write_text(json.dumps(dict(prefix=args.prefix,devices=devices),
            indent=2,allow_nan=False)+"\n")
