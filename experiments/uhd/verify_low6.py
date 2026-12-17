"""Check compressed SiTU vs dense SiTU on the same low-memory training path."""
import ast
import json
from statistics import mean

from compare import require
from summarize import ROOT, RUNS, load, tensor_pair
from verify_low7 import reference_run, verify
from verify_split_replay import BASE, completed

EPOCH = "low6_epoch_pack4a0"
ORDER = ("low6_pack4a0", "low6_buf4a0", "low6_buf4a1", "low6_pack4a1")


def check_path(hits, steps, direct):
    layers = steps * 42
    require(hits["dq_heads"] == 4 and hits["dq_splits"] == 3
            and hits["wide_bwd"] == hits["split_bwd"] == layers
            and hits["checkpoint_pass"] == steps and hits["flash_save"] == 6 * steps
            and hits["flash_recompute"] == 36 * steps, "wrong attention path")
    require(hits["situ_reuse"] == 2 * layers and not hits.get("situ_dense_fallback")
            and hits.get("situ_direct_forward", 0) == 2 * layers * direct
            and hits.get("situ_direct_backward", 0) == layers * direct, "wrong SiTU path")
    if direct:
        raw = hits["situ_input_bytes"]
        require(0 < hits["situ_packet_bytes"] <= hits["situ_storage_bytes"] < raw
                and hits["situ_storage_bytes"] * 256 == raw * 208, "packet accounting")
    return {k: v for k, v in hits.items() if k.startswith("situ_")}


def audit(ref, name):
    d = load(name)
    direct = name.startswith("low6_pack")
    require(d["mode"] == "boost" and not d["native_backward"]
            and d["situ_mode"] == ("packet" if direct else "reuse"), "wrong mode")
    checks = verify(ref, d, 6144)
    counters = check_path(d["kernels"], 3, direct)
    pair = tensor_pair("low7_norm0", name, "verify.safetensors")
    require(pair["names_and_bytes"] == 504, "unexpected tensor count")
    return dict(run=name, mode=d["situ_mode"], counters=counters, mean_s=d["mean"],
                updates_s=[s["seconds"] for s in d["steps"]], final_tensors=pair,
                peak_MiB=d["peak_MiB"], reserved_MiB=d["steps"][-1]["reserved_MiB"], **checks)


def epoch_check():
    d = completed(EPOCH, "a", True, 6144, 13)
    log = (ROOT / "logs" / (EPOCH + ".log")).read_text()
    counters, = [ast.literal_eval(s.removeprefix("RS counters ")) for s in log.splitlines()
                 if s.startswith("RS counters ")]
    d["counters"] = check_path(counters, 6, True)
    require(d["flash_kept"] == [6]*6, "unequal retention")
    d["reference"] = BASE
    return d


def scratch():
    d = load("low7_trace0")
    require(d["traced_step"] == 2 and d["situ_mode"] == "packet", "wrong trace")
    trace = json.loads((RUNS / "low7_trace0" / "peak.json").read_text())
    rows = d["steps"][1]["transfer"]["rows"]
    per_head = ((rows + 127) // 128 * 128) * 128 * 4 * d["kernels"]["dq_splits"]
    require(any(x["size"] == per_head*24 and any("det.py:" in f for f in x["frames"])
                for x in trace["large_live"]), "missing dQ scratch at peak")
    return dict(measured_full_bytes=24*per_head, grouped_shape_bytes=4*per_head,
                full_trace_peak_bytes=trace["measured"])


def main():
    ref = reference_run()
    runs = [audit(ref, name) for name in ORDER]
    times = {mode: mean(d["mean_s"] for d in runs if d["mode"] == mode)
             for mode in ("reuse", "packet")}
    pairs = [100 * (1 - runs[p]["mean_s"] / runs[b]["mean_s"]) for p,b in ((0,1), (3,2))]
    report = dict(gpu=ref["gpu"], resolution=[3840,2160], limit_MiB=6144,
                  activation_pool_GiB=13, warmup_per_run=1, measured_per_run=2,
                  reference_7GiB="low7_norm0", dq_scratch=scratch(), runs=runs,
                  loop_average_s=times, pair_packet_saved_pct=pairs,
                  packet_saved_pct=100*(1-times["packet"]/times["reuse"]),
                  epoch=epoch_check())
    (ROOT / "low6.json").write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")
    print(times, pairs, report["packet_saved_pct"])


if __name__ == "__main__":
    main()
