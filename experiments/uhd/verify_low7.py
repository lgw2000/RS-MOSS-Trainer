"""Verify paired 4K audits without treating a patched control as runnable stock."""
import json
import re
from compare import STATE, require, validate
from summarize import load, tensor_pair, ROOT


def reference_run():
    ref = load("low7_norm0")
    require(ref["mode"] == "stock" and all(ref[k] for k in
            ("stock_stream", "norm_control", "sliced_control", "inplace_control")), "unmatched control")
    return ref


def verify(ref, cur, limit_mib=7168):
    for d in (ref, cur):
        validate(d)
        require("traced_step" not in d and len(d["steps"]) == 3 and d["warmup"] == 1, "audit length")
        require(d["dataset"] == "uhd_tiled" and d["swap"] == 40 and d["seed"] == 42
                and int(d["tile"]) == 1280 and int(d["overlap"]) == 192, "4K config")
        cap = (7168 if d is ref else limit_mib)
        require(0 < d["peak_MiB"] <= cap, "excess VRAM")
        require(re.fullmatch("[0-9a-f]{64}", d.get("first_batch_host","")), "first batch state")
        require(d["kernels"]["flash_save"] == 18 and d["kernels"]["flash_recompute"] == 108,
                "attention retention")
        for step in d["steps"]:
            t = step["transfer"]
            require(0 < step["peak_MiB"] <= step["reserved_MiB"] <= cap, "invalid VRAM")
            require(t["limit"] == cap*2**20 and t["host_budget"] == 13312*2**20, "wrong cap")
            require(t["route"] == "a" and t["packet_format"] == "tile128"
                    and t["midpoints"] == 42 and t["flash"] == 6 and t["a_fallback"] == 0
                    and 0 < t["w_raw"] == t["w_sent"] and t["w_calls"] == 76
                    and t["deferred"] == 90 and t["proj"] == "off" and t["gpu"] == 0
                    and t["codec"] and t["scratch_bytes"] == 32*2**20
                    and step["shape"] == [270,480], "policy")
            require(t["a_calls"] == t["reloads"] == t["packed"] == t["unpacked"] == 90
                    and 0 < t["used"] == t["returned"] == t["a_sent"] <= t["allocated"]
                    <= t["host_budget"], "activation accounting")
    for field in ("gpu", "torch", "torch_cuda", "seed", "original", "rng_initial",
                  "tile", "overlap", "first_batch_host"):
        require(ref[field] == cur[field], field)
    for a,b in zip(ref["steps"], cur["steps"], strict=True):
        for key in ("step", "shape", "lr", "output", *STATE):
            require(a.get(key) == b.get(key), f"{key} differs in step {a['step']}")
        t = b["transfer"]
        for k in ("rows", "w_sent", "a_raw", "a_sent", "used", "returned", "payloads",
                  "allocated", "chunks", "compressed_chunks"):
            require(t[k] == a["transfer"][k], k)
    return dict(host_rng_equal_at_init=cur["host_initial"] == ref["host_initial"],
                matched_first_batch_host=True, loss_norm_pairs=3, full_state_steps=[1,3])


def main():
    reference = "low7_norm0"
    ref = reference_run()
    results = {}
    for tag in ("norm", "native", "full", "buf", "packet"):
        name = f"low7_{tag}0"
        d = load(name)
        check = verify(ref, d)
        if tag != "norm":
            require(d["mode"] == "boost" and d["native_backward"] == (tag=="native"), tag)
            require(d.get("situ_mode","base") == {"buf":"reuse","packet":"packet"}.get(tag,"base"), tag)
        if tag not in ("norm","native"):
            require(d["kernels"]["wide_bwd"] == 126, "unexpected backward")
        pair = tensor_pair(reference,name,"verify.safetensors")
        require(pair["names_and_bytes"] == 504, "parameter count")
        results[tag] = dict(run=name, mean_s=d["mean"], updates_s=[s["seconds"] for s in d["steps"]],
                            peak_MiB=d["peak_MiB"], reserved_MiB=d["steps"][-1]["reserved_MiB"],
                            speedup=ref["mean"]/d["mean"], saved_pct=100*(1-d["mean"]/ref["mean"]),
                            final_tensors=pair, **check)
    counts = load("low7_packet0")["kernels"]
    require(counts["situ_direct_forward"] == 252 and counts["situ_direct_backward"] == 126
            and not counts.get("situ_dense_fallback"), "direct SiTU was skipped")
    detail = {k:v for k,v in counts.items() if k.startswith("situ_")}
    for field in ("packet","storage"):
        detail[field+"_reduction_pct"] = 100*(1-counts["situ_"+field+"_bytes"]/counts["situ_input_bytes"])
    output = dict(gpu=ref["gpu"], initial_host=ref["host_initial"], first_batch_host=ref["first_batch_host"],
                  steps=3, warmup=1, cases=results, situ=detail,
                  wide_backward_saved_s=results["native"]["mean_s"]-results["full"]["mean_s"],
                  situ_added_s=results["packet"]["mean_s"]-results["buf"]["mean_s"])
    (ROOT / "low7.json").write_text(json.dumps(output, indent=2, allow_nan=False)+"\n")
    print([(k,round(v["mean_s"],3),round(v["speedup"],3)) for k,v in results.items()],detail)


if __name__ == "__main__":
    main()
