"""Validate saved LoRAs, accelerator and host measurements, and failed controls."""
import json
import re

from safetensors import safe_open

from compare import require, validate, encoding
from summarize import ROOT, RUNS, load, pair, tensor_pair
from rs_moss.budget import BLOCKS, ROW_BYTES, MiB

GIB = 1 << 30
BASE = "epoch_ref13_r0"
MODEL = "moss_lora.safetensors"


def read_log(label, route, host):
    log = (ROOT / "logs" / (label + ".log")).read_text()
    require("resolution: (3840, 2160)" in log and "6 train images with" in log and
            "blocks_to_swap=40," in log and
            "batch size per device / バッチサイズ: 1" in log, label + ": dataset")
    plans = re.findall(r"PLAN (\d+) 0 (\d+) codec (True|False)", log)
    require(plans and all(int(n) in (32414, 32415) and int(size) == host*1024
                          and flag == str(route == "a") for n, size, flag in plans),
            label + ": plan")
    require(re.search(r"RS Training Boost .*} " + route + r"\s", log), label + ": route")
    return log


def failed(label, route, split, limit=7):
    log = read_log(label, route, 13)
    require("torch.OutOfMemoryError: CUDA out of memory" in log and
            f"{limit}.00 GiB allowed" in log and "recompute_fn" in log and
            "ffn_up_gate" in log and "model saved." not in log, label + ": unexpected failure")
    require(not (RUNS / label / MODEL).exists(), label + ": unexpected saved model")
    completed = int(re.findall(r"(\d+)/6 \[", log)[-1])
    require(completed == (1 if limit == 8 else 0), label + ": different failure step")
    request = float(re.search(r"Tried to allocate ([\d.]+) MiB", log)[1])
    result = dict(label=label, route=route, split_requested=split, limit_MiB=limit*1024,
                  host_budget_GiB=13, updates=completed, status="CUDA OOM during FFN replay",
                  allocation_requested_MiB=request)
    if completed:
        first, = json.loads((RUNS / label / "progress.json").read_text())
        row = first["transfer"]
        require(row["midpoints"] == 28 and row["limit"] == limit * GIB and
                row["host_budget"] == 13*GIB, label + ": inconsistent first update")
        result["first_update_midpoints"] = row["midpoints"]
    return result


def completed(label, route, split, limit_mib, host):
    log = read_log(label, route, host)
    require("model saved." in log and "OutOfMemoryError" not in log, label)
    folder = RUNS / label
    stats = [json.loads(line) for line in (folder / "stream.jsonl").read_text().splitlines()]
    require([s["step"] for s in stats] == list(range(1, 7)), label + ": updates")
    for s in stats:
        count = BLOCKS * (1 + split) + s["flash"]
        require(s["limit"] == limit_mib * MiB and s["packet_format"] == "tile128" and
                s["host_budget"] == host * GIB and s["route"] == route and
                s["gpu"] == 0 and s["proj"] == "off" and s["w_sent"] == s["w_raw"] and
                s.get("midpoints", 0) == BLOCKS * split and
                s["a_calls"] == s["reloads"] == s["unpacked"] == count and
                s["a_raw"] == count * s["rows"] * ROW_BYTES and
                s["a_sent"] == s["returned"] == s["used"] <= s["allocated"] <= host * GIB and
                s["peak_allocated_MiB"] <= s["peak_reserved_MiB"] <= limit_mib, label + ": accounting")
        if split:
            require(s["deferred"] == count, label + ": eager load")
        if route == "a":
            require(s["packed"] == count and s["scratch_bytes"] == 32*MiB and
                    0 < s["used"] < s["a_raw"], label + ": compression")
        else:
            require(s["packed"] == 0 and s["used"] == s["a_raw"], label + ": raw path")
    with safe_open(folder / MODEL, framework="numpy") as f:
        meta = f.metadata()
        for key, expected in dict(ss_steps="6", ss_epoch="1", ss_network_dim="32",
                                  ss_network_alpha="32.0", ss_mixed_precision="bf16",
                                  ss_seed="42", ss_optimizer="torch.optim.adamw.AdamW",
                                  ss_sd_model_name="moss_image_base_bf16.safetensors").items():
            require(meta[key] == expected, label + ": " + key)
    samples = (ROOT / "logs" / (label + ".gpu.csv")).read_text().splitlines()
    require(len(samples) > 500, label + ": incomplete device measurement")
    card = max(int(line.rsplit(",", 1)[1]) for line in samples)
    peak = lambda key: max(s[key] for s in stats)
    result = dict(label=label, status="saved", route=route, limit_MiB=limit_mib,
                  host_budget_GiB=host, steps=len(stats), split_requested=split,
                  flash_kept=[s["flash"] for s in stats],
                  split_blocks=[s.get("midpoints", 0) for s in stats],
                  torch_allocated_peak_MiB=peak("peak_allocated_MiB"),
                  torch_reserved_peak_MiB=peak("peak_reserved_MiB"),
                  nvidia_smi_device_sampled_peak_MiB=card, device_samples=len(samples),
                  activation_payload_peak_GiB=peak("used")/GIB,
                  activation_raw_peak_GiB=peak("a_raw")/GIB,
                  activation_pool_peak_GiB=peak("allocated")/GIB,
                  process_rss_high_water_GiB=peak("host_maxrss_KiB") / (1 << 20),
                  trainer_metadata_seconds=float(meta["ss_training_finished_at"]) -
                                           float(meta["ss_training_started_at"]))
    if label != BASE:
        result["vs_reference"] = tensor_pair(BASE, label, MODEL)
        require(result["vs_reference"]["names_and_bytes"] == 756, "unexpected tensor count")
    return result


def main():
    runs = [completed(BASE, "r", False, 13600, 13),
            failed("epoch7_joint_r0", "r", False),
            failed("epoch7_joint_a0", "a", False),
            failed("epoch7_r0", "r", True),
            completed("epoch7_a0", "a", True, 7168, 13),
            completed("epoch7_ram16_r0", "r", True, 7168, 16)]
    validate(load("traw0"))
    checks = []
    for label in ("compact7_a0", "pool13_act0", "pool16_raw0"):
        d = load(label)
        validate(d)
        p = pair("traw0", label)
        x = d["steps"][0]["transfer"]
        require(encoding(d) == (1280, 192) and d["swap"] == 40, label + ": cache or swaps")
        require(all(s["transfer"]["midpoints"] == BLOCKS for s in d["steps"]), label)
        checks.append(dict(p, limit_MiB=x["limit"]//MiB, host_budget_GiB=x["host_budget"]//GIB))
    doc = dict(gpu=checks[0]["gpu"], resolution=[3840,2160], seed=42, torch=d["torch"],
               boost=True, weight_compression=False, cached_tile_overlap_px=[1280,192],
               device_sample_period_ms=250, epochs=runs, audits=checks,
               incomplete_audit=failed("pool13_raw0", "r", True, 8))
    (ROOT / "split_replay.json").write_text(json.dumps(doc, indent=2, allow_nan=False)+"\n")


if __name__ == "__main__":
    main()
