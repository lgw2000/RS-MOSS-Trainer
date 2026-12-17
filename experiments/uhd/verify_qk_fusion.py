"""Compare direct vs materialized Q/K replay for the same 4K workloads."""
import json
from math import isfinite
from statistics import median, mean

from compare import require, STATE
from summarize import ROOT, load, pair
from verify_qkv import check_mode
from rs_moss.budget import ROW_BYTES, BLOCKS


def microbench(report, gpu):
    trials = report["trials"]
    require(report["gpu"] == gpu and [(t["rows"], t["pattern"]) for t in trials] ==
            [(1,"zeros"), (97,"alternating"), (133,"rand"), (32414,"rand"), (32415,"rand")],
            "Unexpected device or data in kernel test")
    results = {}
    for t in trials:
        require(t["exact"] is True and 0 < t["stored"] < t["raw"] == ROW_BYTES*t["rows"],
                "Failed direct kernel or invalid input size")
        if t["rows"] < 30000:
            continue
        times = {}
        for mode in ("ref", "fused"):
            v = t["ms"][mode]
            require(len(v) == 10 and all(x > 0 and isfinite(x) for x in v)
                    and median(v) == t["medians_ms"][mode], "Incomplete kernel measurement")
            times[mode] = median(v)
        times["saved_pct"] = 100 * (1 - times["fused"]/times["ref"])
        results[t["rows"]] = times
    return results


def placement(a, b):
    # Compare the same cached projections (including the on-wire packet lengths).
    counts = []
    for s, t in zip(a["steps"], b["steps"], strict=True):
        x, y = s["transfer"], t["transfer"]
        require("qk_probe" not in x and "qk_probe" not in y,
                "Instrumented runs cannot be used for step timing")
        require(not any(k.startswith("direct_") for k in x), "Fusion already active in control")
        require({k:v for k,v in x.items() if k != "free"} ==
                {k:v for k,v in y.items() if k != "free" and not k.startswith("direct_")},
                "Packet allocation or transfer policy changed")
        require(y["direct_fallback"] == 0, "Did not use direct path for every cached Q/K")
        for device in ("gpu", "host"):
            n = sum(key in ("q","k") and dest == device for _,key,dest,_ in y["qkv_items"])
            require(n == y["direct_"+device] and n > 0, "Invalid direct device count")
        count = y["direct_gpu"] + y["direct_host"]
        require(count == y["q"]+y["k"] and y["direct_bytes"] == count * ROW_BYTES*y["rows"],
                "Unexplained direct payload")
        require(a["kernels"]["selected_"+str(x["rows"])] ==
                b["kernels"]["selected_"+str(y["rows"])], "Changed backward kernel")
        packed = sum(n for _,k,_,n in y["qkv_items"] if k in ("q","k"))
        require(0 < packed < y["direct_bytes"], "Expected compressed Q/K")
        counts.append(dict(rows=y["rows"], gpu=y["direct_gpu"], host=y["direct_host"],
                           total=count, projection_bytes=y["direct_bytes"], packed_bytes=packed,
                           transfer_bytes=y["w_sent"] + y["a_sent"] + y["returned"]))
    require(a["kernels"]["rotary"] - b["kernels"]["rotary"] ==
            2*sum(item["total"] for item in counts), "Wrong number of regular rotary invocations")
    for r in (a,b):
        # measure.py starts a wall timer once, including the gap between steps.
        times = [s["seconds"] for s in r["steps"][r["warmup"]:]]
        require(all(isfinite(t) and t > 0 for t in times) and sum(times) <= r["loop_seconds"],
                "Measured steps exceed loop time")
    return counts


def routes(data, gpu):
    require(data["gpu"] == gpu and data["gradients"] ==
            dict(rows=191,ordinary=True,fused=True,invalid_size_rejected=True),
            "Missing gradient or truncated input test")
    runs = data["checks"]
    expected = {"raw":[False], "words":[True], "tail":[True, False]}
    require(len(runs)==6 and {(s["direct"],s["pattern"]) for s in runs} ==
            {(d,k) for d in (False,True) for k in expected}, "Incomplete route matrix")
    controls = {s["pattern"]: s for s in runs if not s["direct"]}
    for s in runs:
        # Host and device receive independent random tensors. Only compare
        # lengths for the same deterministic draw across the two modes.
        raw = s["rows"] * ROW_BYTES
        require(s["raw_each"] == raw and s["rows"] == controls[s["pattern"]]["rows"],
                "Unexpected route size")
        for dst in ("host","gpu"):
            size = s[dst]
            require(size == controls[s["pattern"]][dst]
                    and (size == raw if s["pattern"]=="raw" else 0 < size < raw),
                    "Wrong route packet length")
        require(s["exact"] and s["duplicate_rejected"] and s["compressed_chunks"] == expected[s["pattern"]],
                "Route test failed")
    return len(runs)


def paired_probes(p, ref):
    """Same real packet, both transforms. Probe wall times are never step samples."""
    for k in ("gpu","mode","dataset","torch","torch_cuda","rank","alpha","swap","seed",
              "tile","overlap","original","optimizer","deterministic","rng_initial","first_batch_host"):
        require(p[k] == ref[k], "Probe setup changed " + k)
    require(len(p["steps"]) == 2 and p["warmup"] == 0, "Expected two probe updates")
    # The instrumented run records hashes at its last step only. The three-step
    # control does not sample that intermediate state. Compare every shared field.
    stats, savings = [], []
    for s, t in zip(p["steps"], ref["steps"][:2], strict=True):
        for k in ("step","shape","lr","output"):
            require(s[k] == t[k], "Probe update changed " + k)
        for k in STATE:
            if k in s and k in t:
                require(s[k] == t[k], "Probe state changed " + k)
        x, y = s["transfer"], t["transfer"]
        require({k:v for k,v in x.items() if k not in ("free","qk_probe")} ==
                {k:v for k,v in y.items() if k!="free"}, "Probe routing changed")
        targets = {(i,k): (loc,n) for i,k,loc,n in y["qkv_items"] if k in ("q","k")}
        require(len(targets) == x["direct_gpu"] + x["direct_host"] == x["q"] + x["k"]
                and x["direct_fallback"] == 0, "Inconsistent direct replay count")
        step_saving = 0
        for item in x["qk_probe"]:
            key = (item["layer"],item["key"])
            require(key in targets and item["exact"] is True, "Unknown or non-exact packet")
            loc, n = targets.pop(key)
            require(n == item["packed"] and n < x["rows"]*ROW_BYTES, "Probe length mismatch")
            times = item["ms"]
            a, b = (times[k] for k in ("materialize","direct"))
            require(len(a)==len(b)==10 and all(isfinite(v) and v>0 for v in a+b),
                    "Incomplete real Q/K timing")
            diff = median(a)-median(b)
            step_saving += diff
            stats.append((loc, median(a), median(b)))
        require(not targets, "Unmeasured compressed Q/K")
        savings.append(step_saving)
    out = {}
    for loc in ("gpu","host","all"):
        group = [x for x in stats if loc=="all" or x[0]==loc]
        require(group, "Missing probe destination")
        a,b = (median(t[j] for t in group) for j in (1,2))
        out[loc] = dict(packets=len(group), samples_per_packet=10,
                        materialize_ms=a, direct_ms=b, saved_pct=100*(1-b/a),
                        direct_faster=sum(t[2]<t[1] for t in group))
    out["sum_of_packet_median_deltas_ms"] = savings
    return out


def device(i, prefix="qfusion"):
    left, right = [f"{prefix}_{mode}{i}" for mode in ("control", "direct")]
    a,b = load(left),load(right)
    kernel = a["kernels"]["selected_"+str(a["steps"][0]["transfer"]["rows"])]
    for d in a,b:
        check_mode(d,"mixed",kernel,a)
    counts = placement(a,b)
    verify = pair(left,right)
    require(verify["preloop_host_rng_equal"] and verify["first_batch_host_rng_equal"]
            and verify["loss_and_norm_matched"] == 3 and verify["states_matched"] == 2
            and verify["final_parameters"]["names_and_bytes"] == 504, "Verification incomplete")
    ms = microbench(load("qfusion_kernel"+str(i)),a["gpu"])
    n = routes(load("verify_qk_routes_"+str(i)), a["gpu"])
    timed = counts[b["warmup"]:]
    return dict(gpu=a["gpu"], micro_medians_ms=ms, packet_tests=n,
                measured_seconds={name:[s["seconds"] for s in d["steps"][d["warmup"]:]]
                                  for name,d in (("control",a),("direct",b))},
                control_s=a["mean"], direct_s=b["mean"], peak_MiB=[a["peak_MiB"],b["peak_MiB"]],
                backward=kernel, direct_qk=counts, possible_qk_per_step=2*BLOCKS,
                skipped_base_intermediate_GiB_per_step=mean(row["projection_bytes"] for row in timed)/2**30,
                paired=verify)


def combined(i):
    first = device(i)
    second = device(i, "qreverse")
    for field in ("gpu","backward","direct_qk"):
        require(first[field] == second[field], "Reverse comparison changed " + field)
    ref = load(f"qfusion_direct{i}")
    for mode in ("control","direct"):
        name = f"qreverse_{mode}{i}"
        other = load(name)
        pair(f"qfusion_{mode}{i}", name)
        for a,b in zip(ref["steps"],other["steps"],strict=True):
            require(a["transfer"]["qkv_items"] == b["transfer"]["qkv_items"],
                    "Crossover used different packets")
    probes = paired_probes(load(f"qfusion_probe{i}"), ref)
    # Pre-reboot baseline: compare numerical results only, not elapsed time.
    baseline = f"qzip_ref{i}"
    check_mode(load(baseline), "ref", first["backward"], ref)
    previous = pair(baseline, f"qfusion_direct{i}")
    require(previous["preloop_host_rng_equal"] and previous["first_batch_host_rng_equal"]
            and previous["final_parameters"] == first["paired"]["final_parameters"],
            "Non-caching reference mismatch")
    timed = first["direct_qk"][ref["warmup"]:]
    raw = sum(r["projection_bytes"] for r in timed)
    packed = sum(r["packed_bytes"] for r in timed)
    c,d = (mean([first[key],second[key]]) for key in ("control_s","direct_s"))
    return dict(gpu=first["gpu"], real_packets=probes, control_s=c, direct_s=d,
                no_qkv_reference=dict(run=baseline, **{k:previous[k] for k in (
                    "loss_and_norm_matched","states_matched","final_parameters")}),
                cached_qk_fraction=mean(r["total"] for r in timed)/first["possible_qk_per_step"],
                cached_qk_compression_saved_pct=100*(1-packed/raw),
                transfer_GiB_per_step=mean(r["transfer_bytes"] for r in timed)/2**30,
                paired_runs=2, measured_updates_per_mode=4,
                peak_MiB=[max(a,b) for a,b in zip(first["peak_MiB"],second["peak_MiB"],strict=True)],
                mean_saved_ms=1000*(c-d),
                saved_percent=100*(1-d/c), control_then_direct=first, direct_then_control=second)


if __name__ == "__main__":
    report = [combined(i) for i in (0,1)]
    require(report[0]["gpu"] != report[1]["gpu"], "Devices must be distinct")
    (ROOT/"qk_fusion.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    for d in report:
        print(d["gpu"], d["control_s"], d["direct_s"], d["saved_percent"],
              d["real_packets"]["all"])
