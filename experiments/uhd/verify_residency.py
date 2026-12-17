"""Check decoded block reuse against matching controls and raw LoRA bytes."""
import json
from statistics import mean

from compare import require
from summarize import ROOT, load, pair
from verify_packets import GIB, audit, cache_summary, check_match


def without_weights(row):
    """Use all recorded placement data, including the IDs and lengths of QKV."""
    out = dict(row)
    for field in ("w_calls", "w_raw", "w_sent", "residency"):
        out.pop(field, None)
    out["payloads"] = {k: v for k, v in row["payloads"].items() if k != "weights"}
    return out


def verify_schedule(control, trial, mixed):
    """Verify the 13+2 run. Reject OOM fallback, hidden traffic or lost hits."""
    check_match(control, trial, ())
    previous = []
    steps = []
    for x, y in zip(control["steps"], trial["steps"], strict=True):
        a, b = x["transfer"], y["transfer"]
        require("residency" not in a and a["w_calls"] == 76
                and without_weights(a) == without_weights(b), "control or placement changed")
        require(a.get("projection_rows", 0) == (2048 if mixed else 0)
                and a.get("row_calls", 0) == (126 if mixed else 0)
                and not a.get("row_rejected"), "unmatched GEMM dispatch")
        r = b["residency"]
        carry, stay = r["carry"], r["stay"]
        require(len(carry) == 13 and sorted(set(carry)) == carry
                and 2 <= min(carry) and max(carry) + 2 < 42 - b["gpu"]
                and stay == carry[:len(stay)] and len(stay) <= 2
                and (previous or not stay), "unexpected layer selection")
        require(not r["skipped"] and r["incoming"] == len(previous)
                and r["outgoing"] == len(carry) and r["fills"] == len(carry) - len(stay)
                and r["hits_forward"] == previous and r["hits_backward"] == stay[::-1],
                "incorrect reuse order or missing fill")
        hits = len(previous) + len(stay)
        require(a["w_calls"] - b["w_calls"] == hits
                and 0 < r["block_bytes"]
                and all(t["w_raw"] == r["block_bytes"] * t["w_calls"] for t in (a,b))
                and a["w_sent"] - b["w_sent"] == r["saved_bytes"]
                and (0 < r["saved_bytes"] < hits*r["block_bytes"] if hits else not r["saved_bytes"]),
                "weight calls, packet sizes or saved bytes disagree")
        steps.append(dict(step=y["step"], rows=b["rows"], qkv_local=b["qkv_gpu"],
                          qkv_host=b["qkv_host"], control_calls=a["w_calls"],
                          trial_calls=b["w_calls"], forward=len(previous), backward=len(stay),
                          kept_GiB=len(carry)*r["block_bytes"]/GIB,
                          saved_GiB=r["saved_bytes"]/GIB))
        previous = carry
    return steps


def measure(idx, mixed):
    # The desktop was running ComfyUI on GPU 0 when the new local-only
    # controls ran. Pin that one reference to the audited packet series.
    labels = (("stay_base"+idx, "stay_trial"+idx) if mixed else
              ("tlocal0" if idx == "0" else "stay_ref1", "stay_light"+idx))
    runs = [load(label) for label in labels]
    gpu = runs[0]["gpu"]
    require(("4070 Ti SUPER", "5060 Ti")[int(idx)] in gpu, "wrong GPU")
    mode = "shared" if mixed else "local"
    summaries = [audit(run, mode) for run in runs]
    steps = verify_schedule(*runs, mixed)
    result = pair(*labels)
    require(result["final_parameters"]["names_and_bytes"] == 504
            and result["first_batch_host_rng_equal"] and result["preloop_host_rng_equal"],
            "incomplete comparison")
    raw = "traw"+idx
    audit(load(raw), "raw")
    require(pair(raw, labels[1])["final_parameters"] == result["final_parameters"],
            "mismatch against same-GPU raw run")
    result.update(schedule=steps, raw_reference=raw, archived_control=labels[0]=="tlocal0",
                  backward={k: v for k,v in runs[0]["kernels"].items() if k.startswith("selected_")},
                  weight_saved_percent=100*(1-summaries[1]["weight_H2D_GiB"] /
                                            summaries[0]["weight_H2D_GiB"]),
                  weight_saved_GiB=mean(s["saved_GiB"] for s in steps[1:]),
                  wire_saved_percent=100*(1-summaries[1]["total_transfer_GiB"] /
                                          summaries[0]["total_transfer_GiB"]))
    for key, run, label, stats in zip(("control", "trial"), runs, labels, summaries, strict=True):
        require(run["peak_MiB"] <= 13600, "observed allocator peak outside test budget")
        result[key] = {k: stats[k] for k in ("mean_seconds","measured","peak_allocated_MiB",
                                              "weight_H2D_GiB","activation_roundtrip_GiB",
                                              "total_transfer_GiB")}
        result[key]["pinned"] = cache_summary(run, label)
    return result


if __name__ == "__main__":
    report = {mode: [measure(idx, mixed) for idx in "01"]
              for mode, mixed in (("all_qkv", True), ("local_qkv", False))}
    (ROOT/"residency_comparison.json").write_text(json.dumps(report, indent=2) + "\n")
    for mode, items in report.items():
        for a in items:
            print(mode, a["gpu"], *(round(a[k]["mean_seconds"], 3) for k in ("control","trial")),
                  round(a["saved_percent"], 2), round(a["wire_saved_percent"], 2),
                  a["final_parameters"]["names_and_bytes"])
