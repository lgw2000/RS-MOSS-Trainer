"""Check the UHD replay, backward and mixed-bucket experiments against saved runs."""
import argparse
import ast
import json
import math
from collections import Counter
from statistics import mean, median

from summarize import ROOT, RUNS, load, pair, require, summary, tensor_pair
from compare import encoding
from rs_moss.budget import BLOCKS, PAGE, ROW_BYTES


def replay_cost(r):
    """Count only frozen q/k/v and FFN up+gate recomputations, not the whole step."""
    # All four maps share the same input width and input token count. The
    # fraction of their MACs skipped is therefore the fraction of output bytes.
    total_bytes = BLOCKS * (3 * 3072 + 16384) * r["rows"] * 2
    kept = r.get("proj_bytes", 0)
    require(0 <= kept <= total_bytes, "Invalid replay byte count")
    return dict(eligible=4 * BLOCKS, reused=r.get("proj_hits", 0),
                retained_MiB=kept / 2**20, all_MiB=total_bytes / 2**20,
                replay_mac_percent_avoided=100 * kept / total_bytes)


def verify_dispatch(hits, lengths, *, fixed=None):
    selected = Counter()
    for n, count in Counter(lengths).items():
        choice = hits[f"selected_{n}"]
        require(choice in {"base", "wide", "shared"}, "Unknown selection")
        if fixed is not None:
            require(choice == fixed, "Kernel changed in fixed-path experiment")
        require(hits[f"verified_{n}"] >= 2, "Missing bit checks")
        require(hits[f"n_{n}"] == count * 42, "Missed an attention block")
        selected[choice] += count * 42
    require(hits["split_bwd"] == sum(selected.values()), "Backward calls missing")
    require(not hits.get("fallback_bwd") and not hits.get("fallback"), "Native fallback")
    for name in ("wide", "shared"):
        require(hits.get(name + "_bwd", 0) == selected[name], "Wrong kernel counters")
    require(sum(v for k, v in hits.items() if k.startswith("stripe_")) == selected["shared"],
            "Shared runs must be striped")
    expected_tunes = 0 if fixed else len({(n+127)//128 for n in lengths})
    require(sum(k.startswith("tune_seconds_") for k in hits) == expected_tunes,
            "Missing or duplicate tuning")
    return dict(calls=dict(selected), checks={k: v for k, v in hits.items()
                if k.startswith(("selected_", "verified_", "median_ms_", "tune_seconds_", "stripe_"))})


REUSE_SCHEDULES = {"proj_ti_ab": "101", "proj_ti_ba": "110"}


def check_reuse(rows, schedule):
    """Verify actual dispatch and hits including the common warmup."""
    require(len(rows) == len(schedule) and set(schedule) <= {"0", "1"}, "Bad replay schedule")
    for r, flag in zip(rows, schedule, strict=True):
        enabled = flag == "1"
        require(r["proj"] == "both" and r["extra"] == 10 and r["reuse"] is enabled,
                "Projection placement or mode changed")
        expected = (2, 1, 1, 1) if enabled else (0, 0, 0, 0)
        require(tuple(r[k] for k in ("q","k","v","ffn_up_gate")) == expected
                and r["proj_hits"] == sum(expected), "Missing or unexpected projection reuse")


def match_payload(a, b, *, legacy_single_packet=False):
    # Available memory is sampled information. All decisions that affect
    # the packet plan, including actual byte counts, must match.
    variable = {"free", "reuse", "q", "k", "v", "ffn_up_gate", "proj_hits", "proj_bytes"}
    required = {"route", "codec", "rows", "host_budget", "gpu", "flash", "packed",
                "skipped", "used", "allocated", "chunks", "compressed_chunks", "a_raw",
                "a_sent", "a_calls", "a_fallback", "returned", "w_raw", "w_sent", "w_calls"}
    if legacy_single_packet:
        # selective4 used one packet per activation and didn't log chunk counts.
        # Compare all of its actual counters, and reject any split in the new run.
        chunks = {"chunks", "compressed_chunks"}
        require(not chunks.intersection(a) and required <= b.keys()
                and b["chunks"] == b["a_calls"] and b["compressed_chunks"] == b["packed"]
                and b["rows"] * ROW_BYTES <= PAGE and b["a_fallback"] == 0,
                "Expected an unsplit activation per packet")
        required -= chunks
        variable |= chunks
    require(required <= a.keys() and required <= b.keys(), "Missing packet counters")
    for key in (a.keys() | b.keys()) - variable:
        require(key in a and key in b and a[key] == b[key], f"Changed transfer field {key}")


def crossover():
    names = tuple(REUSE_SCHEDULES)
    runs = [load(name) for name in names]
    base = load("proj_ti_both")
    report("proj_ti_both")
    checks = {}
    for name, d in zip(names, runs, strict=True):
        checks[name] = report(name)
        comparison = pair("proj_ti_both", name)
        require(comparison["final_parameters"]["names_and_bytes"] == 504
                and comparison["first_batch_host_rng_equal"] and comparison["preloop_host_rng_equal"],
                "Different model, starting RNG or updates")
        checks[name]["comparison_to_always_on"] = comparison
        for x, y in zip(base["steps"], d["steps"], strict=True):
            match_payload(x["transfer"], y["transfer"])
    matched = []
    for i, (x, y) in enumerate(zip(*(d["steps"] for d in runs), strict=True)):
        match_payload(x["transfer"], y["transfer"])
        if i == 0:
            continue
        off, on = sorted((x, y), key=lambda s: s["transfer"]["reuse"])
        require(not off["transfer"]["reuse"] and on["transfer"]["reuse"], "Not a crossover")
        tx = on["transfer"]
        repeat = base["steps"][i]["seconds"]
        matched.append(dict(step=on["step"], rows=tx["rows"], off=off["seconds"], on=on["seconds"],
                            always_on_repeat=repeat, on_spread_seconds=abs(on["seconds"]-repeat),
                            saved_percent=100*(1-on["seconds"]/off["seconds"]),
                            packed=tx["packed"], sent=tx["a_sent"], returned=tx["returned"],
                            weights=tx["w_sent"], reuse=replay_cost(tx)))
    off = mean(r["off"] for r in matched)
    on = mean(r["on"] for r in matched)
    return dict(runs=checks, schedules=REUSE_SCHEDULES, matched=matched, mean_off=off, mean_on=on,
                mean_saved_seconds=off-on,
                max_on_spread_seconds=max(r["on_spread_seconds"] for r in matched),
                mean_always_on_repeat=mean(r["always_on_repeat"] for r in matched),
                saved_percent=100*(1-on/off), same_transfer_plan_and_bytes=True)


def report(name):
    d = load(name)
    result = summary(d)
    require(d["dataset"] == "uhd_tiled" and encoding(d) == (1280, 192)
            and d["swap"] == 40 and all(s["shape"] == [270, 480] for s in d["steps"]),
            "Not the UHD tiled training profile")
    require(d["warmup"] == 1 and len(d["steps"]) == 3, "UHD update count")
    require(all(math.isfinite(s["seconds"]) and s["seconds"] > 0 for s in d["steps"]),
            "Invalid update timing")
    result["first_seconds"] = d["steps"][0]["seconds"]
    # Excludes audit digest/IO between the untimed warmup and first timed step.
    result["first_plus_loop_seconds"] = result["first_seconds"] + d["loop_seconds"]
    if d["mode"] == "boost":
        tx = [s["transfer"] for s in d["steps"]]
        require(all(r["flash"] == 42 and r["route"] == "auto" for r in tx), "Cache changed")
        require(d["kernels"]["flash_save"] == BLOCKS * len(tx)
                and not d["kernels"].get("flash_recompute"), "Unexpected attention replay")
        both = name in ("proj_both", "proj_ti_both")
        controls = {"proj_control": "wide", "proj_ti_control": "shared",
                    "proj_both": "wide", "proj_ti_both": "shared"}
        controls.update(dict.fromkeys(REUSE_SCHEDULES, "shared"))
        budget = (10752 if name in controls else 10240) << 20
        require(all(r["host_budget"] == budget and r["limit"] == 13600 << 20 for r in tx),
                "Run limits changed")
        result["projections_per_step"] = [
            {k: r.get(k, 0) for k in ("extra", "q", "k", "v", "ffn_up_gate", "proj_hits")}
            for r in tx]
        result["projection_cost_per_step"] = [replay_cost(r) for r in tx]
        expected = {"proj_q": ("qkv", 7, 0, 0, 0), "proj_group": ("group", 2, 2, 2, 0),
                    "proj_ffn": ("ffn", 0, 0, 0, 1)}.get(name, ("off", 0, 0, 0, 0))
        if name in REUSE_SCHEDULES:
            check_reuse(tx, REUSE_SCHEDULES[name])
        for r in tx:
            if name in REUSE_SCHEDULES:
                continue
            actual = (r.get("proj", "off"), *(r.get(k, 0) for k in ("q","k","v","ffn_up_gate")))
            if both:
                require(actual == ("both", 2, 1, 1, 1) and r["extra"] == 10,
                        f"{name} did not reuse the recorded QKV and FFN mix")
                require(r["proj_hits"] == sum(actual[1:]), "Missing combined replay")
                continue
            require(actual == expected, f"{name} did not test the reported projections")
            require(r.get("proj_hits", 0) == sum(expected[1:]), "Projection not reused")
        if name.endswith("pick") or name in controls:
            fixed = controls.get(name)
            result["routing"] = verify_dispatch(d["kernels"], [r["rows"] for r in tx], fixed=fixed)
    return result


def microbench(name, variants):
    record = load(name)
    require(record["rows"] == 32414, "Unexpected kernel probe shape")
    out = {}
    for key in variants:
        values = record["ms"][key]
        require(key not in record["skipped"] and len(values) == 4 and all(t > 0 for t in values),
                "Incomplete or failed kernel probe")
        require(median(values) == record["median_ms"][key], "Incorrect kernel timing")
        out[key] = dict(median_ms=median(values), extra_MiB=record["extra_MiB"][key])
    return dict(device=record["device"], rows=record["rows"], variants=out)


def edges(index, label):
    checks = load(f"verify_stripes_{index}")
    require(checks["gpu"] == load(label)["gpu"], "Boundary tests used another device")
    require(checks["cuda_rng_unchanged"] is True, "Boundary tests changed training RNG")
    boundary = checks["boundary"]
    require(boundary == 11264, "Unexpected test boundary")
    expected = {(boundary + delta, mode) for delta in (-1, 0, 1, 33, 65)
                for mode in ("wide", "shared")}
    require(len(checks["checked"]) == len(expected) and
            {(s["n"], s["mode"]) for s in checks["checked"]} == expected,
            "Incomplete boundary tests")
    for s in checks["checked"]:
        require(s["checks"] == 2 and s["stripe"] == (boundary if s["mode"]=="shared" else 0),
                "Wrong mode or missing gradient check")
    return checks


def mixed(label):
    def read(name):
        return [json.loads(line) for line in (RUNS/name/"stream.jsonl").read_text().splitlines()]
    before, after = read("mixfinal"), read(label)
    require(len(before) == len(after) == 4, "Expected 4 mixed-resolution updates")
    for a, b in zip(before, after, strict=True):
        for k in ("step", "rows", "gpu", "flash", "packed", "codec", "a_sent", "returned"):
            require(a[k] == b[k], "Mixed cache differs at " + k)
        require(b["proj"] == "off" and b["proj_hits"] == 0, "Unexpected projection cache")
    log = (ROOT/"logs"/(label+".log")).read_text()
    hits = ast.literal_eval(log.rsplit("RS counters ", 1)[1].splitlines()[0])
    saved = tensor_pair("mixref", label, "moss_lora.safetensors")
    require(saved["names_and_bytes"] == 756, "Incomplete saved LoRA")
    return dict(steps=after, saved=saved, routing=verify_dispatch(hits, [r["rows"] for r in after]))


def build(labels, mixed_label=None):
    data = dict(runs={}, comparisons=[])
    for a, b in labels:
        for name in (a, b):
            if name not in data["runs"]:
                data["runs"][name] = report(name)
        row = pair(a, b)
        if b.endswith("pick") and a != "refhost4":
            # Isolate the new backward kernels. Even an extra activation
            # packet would make this an ambiguous comparison.
            for first, second in zip(load(a)["steps"], load(b)["steps"], strict=True):
                # Earlier baselines predate projection cache instrumentation.
                match_payload({"extra": 0, "proj": "off", **first["transfer"]}, second["transfer"],
                              legacy_single_packet=a == "selective4")
            row["same_transfer_plan_and_bytes"] = True
            if a == "selective4":
                row["legacy_single_packet_baseline"] = True
            require(row["first_batch_host_rng_equal"] is True and row["preloop_host_rng_equal"],
                    "Unexpected host RNG change")
        if b.endswith("both"):
            ref, trial = (data["runs"][i] for i in (a, b))
            require(ref["routing"]["calls"] == trial["routing"]["calls"] and
                    ref["host_limit_GiB"] == trial["host_limit_GiB"] == 10.5,
                    "Combined replay needs a matched control")
            for first, second in zip(load(a)["steps"], load(b)["steps"], strict=True):
                for key in ("rows", "gpu", "flash", "w_sent", "limit", "host_budget", "route"):
                    require(first["transfer"][key] == second["transfer"][key],
                            f"{a}/{b} control changed at {key}")
            row["extra_transfer_GiB"] = trial["total_transfer_GiB"] - ref["total_transfer_GiB"]
        require(row["final_parameters"]["names_and_bytes"] == 504, "Missing trained parameters")
        durations = [data["runs"][i]["first_plus_loop_seconds"] for i in (a,b)]
        row["saved_percent_including_first"] = 100 * (1 - durations[1]/durations[0])
        data["comparisons"].append(row)
        print(a, b, round(row["saved_percent"], 3), round(row["saved_percent_including_first"], 3))
    if mixed_label:
        data["mixed"] = mixed(mixed_label)
        print("mixed", data["mixed"]["saved"], data["mixed"]["routing"]["calls"])
    return data


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--mixed", required=True)
    parser.add_argument("--both", action="store_true", help="Include the 10.5 GiB QKV and FFN runs")
    parser.add_argument("--edges", action="store_true", help="Verify the two GPU stripe boundary runs")
    parser.add_argument("--crossover", action="store_true", help="Verify the matched-payload crossover")
    args = parser.parse_args()
    labels = [("proj_ref", "proj_" + name) for name in ("q", "ffn", "group", "wide", "pick")]
    labels += [("selective4", "proj_pick"), ("refhost4", "proj_pick"),
               ("ti_auto4", "proj_strip"), ("ti_auto4", "proj_ti_pick")]
    if args.both:
        labels += [("proj_control", "proj_both"), ("proj_ti_control", "proj_ti_both")]
    data = build(labels, args.mixed)
    if args.edges:
        data["edges"] = [edges(i, label) for i, label in enumerate(("proj_pick", "proj_ti_pick"))]
    if args.crossover:
        data["crossover"] = crossover()
        print("payload matched", data["crossover"]["saved_percent"])
    data["backward_only"] = {
        "bwd_4070": microbench("bwd_4070", ["old", "wide", "ds_32_32_1"]),
        "strips_5060": microbench("strips_5060", ["old", "wide", "ds_32_32_1", "strip_11264_1"]),
    }
    (ROOT/"backward.json").write_text(json.dumps(data, indent=2, allow_nan=False)+"\n")
