"""Audit the 4K packet experiment against the matched RS recompute path.

This reads the original saved parameters on LiveStorage. The report contains
per-device comparisons only, including transfer payloads in both directions.
"""
import ast
import json
from math import isfinite
from statistics import mean, median

from compare import require, STATE, encoding
from rs_moss.budget import BLOCKS, ROW_BYTES, FFN_ROW_BYTES
from summarize import ROOT, load, pair, summary

GIB = 1 << 30
MODES = ("raw", "stream", "ctrl", "flow", "pack", "ffn", "shared", "local")
ROWS = (32414, 32414, 32415)


def cache_summary(run, label):
    """Separate the once-per-run extra pinned copy from per-step wire bytes."""
    cache = run.get("weight_cache")
    if cache is None:
        # Earlier measurements only emitted the preparation record to stdout.
        with (ROOT/"logs"/(label+".log")).open(errors="replace") as log:
            entries = [line.removeprefix("PREFLIGHT ") for line in log if line.startswith("PREFLIGHT ")]
        require(len(entries) <= 1, "ambiguous weight preparation")
        cache = ast.literal_eval(entries[0]) if entries else {}
    step = run["steps"][0]["transfer"]
    if step["route"] == "r":
        require(cache == {}, "unexpected compressed weight copy")
        return dict(extra_pinned_GiB=0, init_seconds=0)
    require(cache and cache["prepared"] == run["swap"]
            and cache["raw_weight_bytes"] * step["w_calls"] == step["w_raw"] * run["swap"]
            and 0 < cache["weight_cache_bytes"] < cache["raw_weight_bytes"]
            and isfinite(cache["init_seconds"]) and cache["init_seconds"] > 0,
            "invalid weight preparation")
    return dict(extra_pinned_GiB=cache["weight_cache_bytes"]/GIB, init_seconds=cache["init_seconds"])


def check_step(r, mode, *, warmup=False):
    qkv = mode not in ("raw", "stream")
    mixed = qkv and mode != "local"
    pack = mode != "raw"
    n = r["rows"]
    ffn = r["ffn_up_gate"]
    require(r["packet_format"] == "tile128" and r["workspace"] == (26 if mixed else 22)
            and r["gpu"] == (17 if mixed and not warmup else 21)
            and r["route"] == ("b" if pack else "r") and r["codec"] == pack
            and r["limit"] == 13600 << 20 and r["host_budget"] == 32 * GIB
            and r["flash"] == BLOCKS and r["reuse"], "unmatched placement or budget")
    require((ffn > 0) == (mode == "ffn"), "wrong FFN schedule")
    require(r["packed"] == (r["a_calls"] if pack else 0) and
            r["compressed_chunks"] == (r["chunks"] if pack else 0),
            "missing or partially encoded host packet")
    p = r["payloads"]
    counts = dict(weights=r["w_calls"], x=BLOCKS if qkv else BLOCKS-r["gpu"], attention=BLOCKS)
    if qkv:
        q_total = r["q"] + r["k"] + r["v"]
        if mixed:
            require(r["all_qkv"] and r["qkv_mode"] == "mixed" and
                    all(r[k] == BLOCKS for k in "qkv"), "missing projection")
        else:
            require(not r.get("all_qkv") and r["qkv_mode"] == "vram"
                    and r["qkv_host"] == r["qkv_host_bytes"] == 0
                    and 0 < q_total == r["qkv_gpu"] < 3 * BLOCKS,
                    "local retention must use only freed GPU bytes")
        counts.update({k:r[k] for k in "qkv" if r[k]})
        require(r["direct_host"] == r["qkv_host"] and r["direct_gpu"] == r["qkv_gpu"]
                and r["direct_fallback"] == r["qkv_raw_fallback"] == 0
                and r["direct_bytes"] == q_total * n * ROW_BYTES
                and r["v_replay"] == r["v"] and r["packed_add"] == q_total,
                "incomplete direct replay")
        if ffn:
            counts["ffn_up_gate"] = ffn
        for key in "qkv":
            sizes = [b for _, k, _, b in r["qkv_items"] if k == key]
            require(len(sizes) == r[key] and sum(sizes) == p.get(key,{}).get("stored",0),
                    "QKV placement mismatch")
    else:
        require(r["proj_hits"] == r["packed_add"] == 0, "unexpected projection")
    flow = mode in ("flow", "shared", "local")
    require(r.get("rotary_pack",False) == r.get("pipeline",False) == flow
            and r.get("rotary_calls",0) == (r["q"] + r["k"] if flow else 0)
            and r.get("swaps",0) == (r["a_calls"] if flow else 0), "incorrect producer or DMA path")
    require(counts.keys() == p.keys(), "missing or unexpected packet group")
    for key, count in counts.items():
        width = FFN_ROW_BYTES if key == "ffn_up_gate" else ROW_BYTES
        item = p[key]
        size = r["w_raw"] if key == "weights" else n * width * count
        require(item["raw"] == size and item["items"] == count and
                item["compressed"] == (count if pack else 0)
                and 0 < item["stored"] <= size and (item["stored"] < size) == pack,
                "incorrect payload for " + key)
    require(r["w_sent"] == p["weights"]["stored"], "weight accounting")
    local = r.get("x_local_bytes",0) + r.get("qkv_gpu_bytes",0)
    sent = sum(v["stored"] for k,v in p.items() if k != "weights") - local
    require(sent == r["a_sent"] == r["returned"], "local bytes counted on bus")


def audit(run, mode):
    s = summary(run)
    require(mode in MODES and run["mode"] == "boost"
            and run["dataset"] == "uhd_tiled" and encoding(run) == (1280,192)
            and run["swap"] == 40 and run["warmup"] == 1 and len(run["steps"]) == 3,
            "wrong training setup")
    for i,(step,rows) in enumerate(zip(run["steps"], ROWS, strict=True)):
        require(step["shape"] == [270,480] and step["transfer"]["rows"] == rows
                and step["seconds"] > 0 and isfinite(step["seconds"]), "bad step")
        require(all((k in step) == (i != 1) for k in STATE), "missing state check")
        check_step(step["transfer"], mode, warmup=(i == 0))
    tx = [x["transfer"] for x in run["steps"][1:]]
    s["weight_H2D_GiB"] = mean(r["w_sent"] for r in tx)/GIB
    s["activation_roundtrip_GiB"] = mean(r["a_sent"] + r["returned"] for r in tx)/GIB
    s["qkv_host_roundtrip_GiB"] = mean(2*r.get("qkv_host_bytes",0) for r in tx)/GIB
    s["qkv_host"] = [r.get("qkv_host",0) for r in tx]
    s["qkv_gpu"] = [r.get("qkv_gpu",0) for r in tx]
    s["qkv_per_projection"] = [{k:r.get(k,0) for k in "qkv"} for r in tx]
    s["qkv_gpu_GiB"] = mean(r.get("qkv_gpu_bytes",0) for r in tx)/GIB
    s["ffn"] = [r["ffn_up_gate"] for r in tx]
    s["packet_sizes"] = {}
    for key in sorted(set().union(*(r["payloads"] for r in tx))):
        raw, stored = (mean(r["payloads"].get(key,{}).get(field,0) for r in tx)
                       for field in ("raw","stored"))
        s["packet_sizes"][key] = dict(raw_GiB=raw/GIB, stored_GiB=stored/GIB,
                                      saved_percent=100*(1-stored/raw))
    return s


def check_match(a,b,fields):
    for n in set(ROWS):
        key = "selected_" + str(n)
        require(a["kernels"][key] == b["kernels"][key], "different backward kernels")
    for x,y in zip(a["steps"],b["steps"],strict=True):
        for key in fields:
            require(x["transfer"][key] == y["transfer"][key], f"different {key}")


def kernels(gpu,idx):
    producer, pipeline, gemm = [load(name+idx) for name in ("typed_producer","typed_pipeline","reboot_gemm")]
    bits = load("typed_tile"+idx)
    require(all(d["gpu"] == gpu for d in (producer,pipeline,gemm,bits)), "wrong microbenchmark GPU")
    require([x[0] for x in bits["bits"]] == [65536,8388608,1024,128,384,65536,128]
            and [x[2] for x in bits["bits"]] == [False,False,True,False,False,False,False],
            "missing exhaustive BF16 test")
    require([r["rows"] for r in pipeline["runs"]] == [1024,4097,2047] and
            all(r["exact"] and r["swaps"] == 12 and r["raw"] == 2 for r in pipeline["runs"]),
            "pipeline test failed")
    require([(t["rows"],t["kind"]) for t in producer["runs"]] ==
            [(1,"zeros"),(63,"fallback"),(177,"rand"),(32414,"rand"),(32415,"rand")],
            "missing producer test")
    out = {}
    for t in producer["runs"]:
        n = t["rows"]
        require(t["exact"] and 0 < t["stored"] <= t["raw"] == n*ROW_BYTES
                and (t["stored"] == t["raw"]) == (t["kind"] == "fallback"), "producer failure")
        if n not in ROWS:
            continue
        times = {}
        for fn in ("baseline","producer"):
            samples = t["samples"][fn]
            require(len(samples) == 10 and all(isfinite(x) and x>0 for x in samples)
                    and median(samples) == t["median_ms"][fn], "producer timing")
            times[fn] = median(samples)
        times["saved_percent"] = 100*(1-times["producer"]/times["baseline"])
        v = gemm["shapes"][str(n)]
        for test in v.values():
            require(test["wrong_base"] == test["wrong_output"] == 0 and
                    test["ms"] == median(test["samples"]) > 0, "GEMM mismatch")
        times["mm_then_pack_add"] = v["mm_then_pack_add"]["ms"]
        times["best_combined_mm"] = min(t["ms"] for k,t in v.items() if k.startswith("mm_pack_add_"))
        out[n] = times
    return out


def typed(gpu, idx):
    """The independent hooks audit is not a full FP16 MOSS training run."""
    snapshots = load("typed_tensor"+idx)
    hooks = load("typed_hooks"+idx)
    require(snapshots["gpu"] == hooks["gpu"] == gpu, "wrong snapshot GPU")
    types = ("torch.bfloat16", "torch.float16")
    paths = {(dt,host) for dt in types for host in (True,False)}
    runs = snapshots["runs"]
    require(len(runs) == len(paths) and {(r["dtype"],r["host"]) for r in runs} == paths
            and snapshots["raw_tests"] == 10, "missing snapshot path")
    for r in runs:
        require(r["exhaustive"] == 1 << 16 and r["shape_tests"] == 19
                and r["escapes"] == 90 and all(r[k] for k in ("exact","mixed","fallback","cross_stream")),
                "incomplete snapshot validation")
    cases = {(dt,host,8 << 20) for dt,host in paths} | {(dt,True,128 << 10) for dt in types}
    tests = hooks["runs"]
    require(len(tests) == len(cases) and {(t["dtype"],t["host"],t["budget"]) for t in tests} == cases,
            "missing hook configuration")
    for t in tests:
        require(t["checks"] == 57 and t["exact"] and len(t["steps"]) == 3, "hook state mismatch")
        for r in t["steps"]:
            require(r["calls"] == r["skipped"] + r["packed"] + r["over_budget"] + r["incompressible"]
                    and 0 < r["packed"] == r["restored"]
                    and 0 < r["packet_bytes"] <= t["budget"] and r["packet_bytes"] < r["original_bytes"]
                    and (r["over_budget"] > 0) == (t["budget"] == 128 << 10), "hook budget or replay")
    return dict(patterns_per_dtype_per_location=65536, snapshot_paths=len(paths),
                hook_runs=len(tests), hook_byte_checks=sum(t["checks"] for t in tests))


def device(idx):
    name = {m:"t"+m+idx for m in MODES}
    runs = {m:load(n) for m,n in name.items()}
    data = {m:audit(run,m) for m,run in runs.items()}
    for m,run in runs.items():
        data[m]["weight_cache"] = cache_summary(run, name[m])
    device_name = runs["raw"]["gpu"]
    same = ("gpu","workspace","a_calls","a_raw","w_calls","w_raw")
    check_match(runs["raw"],runs["stream"],same)
    check_match(runs["stream"],runs["local"],same+("a_sent","returned","w_sent"))
    for x,y in zip(runs["stream"]["steps"],runs["local"]["steps"],strict=True):
        a,b = x["transfer"], y["transfer"]
        require(a["payloads"]["attention"] == b["payloads"]["attention"]
                and a["payloads"]["x"]["stored"] == b["payloads"]["x"]["stored"] - b["x_local_bytes"],
                "different block input or attention traffic")
    check_match(runs["ctrl"],runs["flow"],same+("a_sent","w_sent","payloads","qkv_items"))
    check_match(runs["flow"],runs["shared"],same+("a_sent","w_sent","payloads","qkv_items"))
    check_match(runs["pack"],runs["ffn"],("gpu","workspace","w_sent","qkv_items"))
    checks = {}
    for left,right in (("raw","stream"),("raw","flow"),("stream","flow"),("ctrl","flow"),("pack","ffn"),
                       ("flow","shared"),("raw","shared"),("raw","local"),("stream","local"),
                       ("raw","ffn")):
        check_match(runs[left],runs[right],())
        check = pair(name[left],name[right])
        require(check["final_parameters"]["names_and_bytes"] == 504 and
                check["first_batch_host_rng_equal"] and check["preloop_host_rng_equal"],
                "incomplete state comparison")
        check["traffic_saved_percent"] = 100*(1-data[right]["total_transfer_GiB"]/
                                             data[left]["total_transfer_GiB"])
        check["same_placement"] = (left,right) in {("raw","stream"),("ctrl","flow"),("flow","shared")}
        check["step_2_warm_saved_percent"], check["step_3_with_first_shape_probe_saved_percent"] = [
            100*(1-b/a) for a,b in zip(data[left]["measured"],data[right]["measured"], strict=True)
        ]
        checks[left+"_to_"+right] = check
    require(len({c["final_parameters"]["sha256"] for c in checks.values()}) == 1,
            "final parameters differ across comparisons")
    return dict(gpu=device_name, runs=data, comparisons=checks, kernel_ms=kernels(device_name,idx),
                standalone=typed(device_name,idx))


if __name__ == "__main__":
    devices = [device(str(i)) for i in (0,1)]
    require(devices[0]["gpu"] != devices[1]["gpu"], "duplicate device")
    path = ROOT/"packet_comparison.json"
    path.write_text(json.dumps(devices, indent=2, allow_nan=False)+"\n")
    print(path)
