"""Offline check of Triton specializations from this experiment. No CUDA context."""
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import subprocess

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "rs_moss/ops/qk_decode.py"


def inspect(cache, binaries):
    source = SOURCE.read_text().splitlines()
    def disassemble(flag, cubin):
        return subprocess.run([binaries / "cuobjdump", flag, cubin],
                              env={**os.environ, "PATH": f'{binaries}:{os.environ["PATH"]}'},
                              check=True, capture_output=True, text=True).stdout

    rows = []
    for cubin in sorted(cache.glob("*/_project.cubin")):
        ptx = cubin.with_suffix(".ptx").read_text()
        if f'"{SOURCE}"' not in ptx or cubin.stat().st_mtime < SOURCE.stat().st_mtime:
            continue
        meta = json.loads(cubin.with_suffix(".json").read_text())
        lines = []
        location = None
        for line in ptx.splitlines():
            match = re.search(r"\.loc\s+1\s+(\d+)\s+", line)
            if match:
                location = int(match[1])
            if "st.global" in line:
                lines.append(source[location-1].strip())
        stores = [re.match(r"tl.store\((\w+)", line) for line in lines]
        if not all(stores) or sorted(m[1] for m in stores) != ["Inv", "X", "Y"]:
            raise ValueError(f"Unexpected PTX stores {lines}")
        sass = disassemble("-sass", cubin)
        usage = disassemble("-res-usage", cubin)
        ops = re.findall(r"\bSTG[.\w]*", sass)
        if (len(ops) != 3 or re.search(r"\b(?:LDL|STL|STS|ATOM|RED)\b", sass)
                or meta["global_scratch_size"] != 0 or "LOCAL:0 " not in usage):
            raise ValueError(f"Review memory accesses for {cubin}")
        rows.append(dict(arch=meta["arch"], triton_hash=meta["hash"],
                         cubin_sha256=hashlib.sha256(cubin.read_bytes()).hexdigest(),
                         registers=int(re.search(r"REG:(\d+)", usage)[1]),
                         global_store_instructions=ops, destinations=lines, local_bytes=0))
    if not rows:
        raise ValueError("No matching cache entries")
    return rows


if __name__ == "__main__":
    triton = Path(importlib.util.find_spec("triton").origin).parent
    cache = Path(os.getenv("TRITON_CACHE_DIR", Path.cwd()/".triton"))
    report = inspect(cache, triton / "backends/nvidia/bin")
    (ROOT/"results/qk_instructions.json").write_text(json.dumps(report,indent=2)+"\n")
    for item in report:
        print(item["arch"], item["registers"], item["global_store_instructions"])
