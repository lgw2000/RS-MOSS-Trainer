"""Cross-check the public CSV against the recorded update and epoch summaries."""
import csv
import json
import math
from pathlib import Path
from statistics import mean
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from compare import validate, require


def read(name):
    return json.loads((ROOT / (name + ".json")).read_text(encoding="utf-8"))


def main():
    with (ROOT / "report/measurements.csv").open(encoding="utf-8-sig", newline="") as src:
        rows = list(csv.reader(src))[1:]
    require(len(rows) == len({r[1] for r in rows}) == 22, "Wrong run count")
    epochs = {e["label"]: e for e in read("split_replay")["epochs"]}
    low = read("low6")
    epochs[low["epoch"]["label"]] = low["epoch"]
    timings = {}
    weights = set()
    for kind, name, cap, label, seconds, steps, avg, peak, device, rss, notes in rows:
        if kind == "단기":
            r = read("results/" + name)
            validate(r)
            require(r["dataset"] == "uhd_tiled" and int(r["tile"]) == 1280
                    and len(r["steps"]) == 3 and r["warmup"] == 1 and r["swap"] == 40
                    and all(s["shape"] == [270,480] for s in r["steps"]), name)
            require(int(cap) >= float(peak) == r["peak_MiB"], name)
            # The timer includes the gaps between the two measured updates.
            require(float(seconds) == r["mean"] == r["loop_seconds"] / 2, name)
            weights.add(r["steps"][-1]["weights"]["sha256"])
            timings[name] = float(seconds)
        elif name == "tiledstock4":
            # The original failure log is not published.
            require(kind == "OOM" and not seconds and int(cap) == 13600, name)
        else:
            e = epochs.pop(name)
            require(int(cap) == e["limit_MiB"] and int(steps) == e.get("steps", e.get("updates")), name)
            if kind == "저장":
                require(e["status"] == "saved" and float(peak) == e["torch_allocated_peak_MiB"]
                        and float(device) == e["nvidia_smi_device_sampled_peak_MiB"]
                        and math.isclose(float(avg), e["trainer_metadata_seconds"]/int(steps))
                        and math.isclose(float(rss), e["process_rss_high_water_GiB"]*1024), name)
            else:
                require(kind == "OOM" and "OOM" in e["status"], name)
    require(not epochs and len(timings) == 14 and len(weights) == 1, "Final weight digests")
    require(low["epoch"]["vs_reference"]["names_and_bytes"] == 756, "Saved LoRA count")
    regular, packet = [mean(timings[f"low6_{mode}4a{i}"] for i in range(2))
                       for mode in ("buf","pack")]
    saved = 100 * (1 - packet/regular)
    require(math.isclose(saved, low["packet_saved_pct"]), "SiTU savings")
    print(f"22 rows, 14 matching final weight digests. 13600 MiB throughput ratio "
          f"{timings['refhost4']/timings['proj_pick']:.2f}x. 6144 MiB SiTU "
          f"{regular:.3f} -> {packet:.3f} s/step ({saved:.2f}% less).")


if __name__ == "__main__":
    main()
