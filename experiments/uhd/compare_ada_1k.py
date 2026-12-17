"""Compare recorded training tensors for the stock and Ada mixed-1K profiles."""

import argparse
import json
import re
from collections import Counter
from pathlib import Path

from compare import STATE, encoding, require, validate
from rs_moss.ada import ROWS


def compare_ada(stock, ada):
    require(stock["mode"] == "stock" and ada["mode"] == "boost", "Provide stock, then Ada")
    require((stock["swap"], ada["swap"]) == (32, 18), "Expected 32 and 18 swapped blocks")
    for report in (stock, ada):
        validate(report)
        require(report["dataset"] == "mix1k" and encoding(report) == (1280, 192), "Wrong dataset or VAE")
        require(
            not any(report.get(k) for k in ("stock_stream", "reference_host", "native_backward")),
            "Unexpected control or backward mode",
        )
        rows = report["steps"]
        require(
            report["warmup"] == 6 and len(rows) == 18 and rows[0]["step"] == 1,
            "Expected 6 warmup and 12 measured updates",
        )
        for start in (0, 6, 12):
            shapes = Counter(tuple(r["shape"]) for r in rows[start : start + 6])
            require(shapes == {(128, 128): 2, (96, 168): 2, (168, 96): 2}, "Unexpected mixed-1K shapes")
        require(re.fullmatch("[0-9a-f]{64}", report["first_batch_host"]), "Missing first batch RNG")
    for key in ("gpu", "torch", "torch_cuda", "seed", "original", "rng_initial", "first_batch_host"):
        require(stock[key] == ada[key], "Mismatch in " + key)
    for a, b in zip(stock["steps"], ada["steps"]):
        for key in ("step", "shape", "lr", "output", *STATE):
            require(a.get(key) == b.get(key), f"Step {a['step']} mismatch in {key}")
    hits = ada["kernels"]
    for key in ("split_bwd", "shared_bwd", "chain_dx", "ffn_compact", "tail_first_enabled"):
        require(hits.get(key) == 42 * 18, "Incomplete Ada coverage for " + key)
    for n in ROWS:
        require(hits.get(f"producer_{n}") and hits.get(f"verified_{n}"), f"Missing verification for {n}")
    return dict(
        stock_s=stock["mean"],
        ada_s=ada["mean"],
        throughput_ratio=stock["mean"] / ada["mean"],
        swapped_blocks=[stock["swap"], ada["swap"]],
        host_initial_equal=stock["host_initial"] == ada["host_initial"],
        first_batch_host_equal=True,
        loss_and_norm=18,
        state_samples=7,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stock", type=Path)
    parser.add_argument("ada", type=Path)
    args = parser.parse_args()
    try:
        print(
            json.dumps(
                compare_ada(json.loads(args.stock.read_text()), json.loads(args.ada.read_text())),
                indent=2,
            )
        )
    except (KeyError, TypeError, ValueError, OSError) as exc:
        parser.error(str(exc))
