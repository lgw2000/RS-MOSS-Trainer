#!/bin/bash
# One-time setup on a rented GPU server. Safe to run again: finished steps are skipped.
set -euo pipefail
cd "$(dirname "$0")"
P="${PYTHON:-python3.12}"
missing=()
for tool in "$P" git g++ nvidia-smi "${NVCC:-nvcc}"; do command -v "$tool" >/dev/null || missing+=("$tool"); done
if (( ${#missing[@]} )); then
    echo "Missing: ${missing[*]}. Needs Python 3.12 (with venv), Git, g++ and CUDA Toolkit 13.0 or 13.1." >&2
    exit 2
fi
[[ -x .venv/bin/python ]] || "$P" -m venv .venv
source .venv/bin/activate
python -m pip install -q -U pip setuptools wheel
[[ -f .runtime/revision ]] || python bootstrap.py
python -m pip install -q torch==2.14.0 torchvision==0.29.0 --index-url https://download.pytorch.org/whl/cu130
python -m pip install -q triton==3.8.0
(cd .runtime/stock && python -m pip install -q -r requirements.txt)
python -m pip install -q onnxruntime  # judge.py
[[ -f rs_moss/build/kv.so ]] || python build_kernel.py
[[ -f rs_moss/build/ada_dstream.so ]] || python build_kernel.py --blackwell
python -m unittest discover -s . -p 'test_*.py'
CUDA_VISIBLE_DEVICES="${GPU:-0}" CUBLAS_WORKSPACE_CONFIG=:4096:8 python -m rs_moss.preflight
echo "Ready. Next: source .venv/bin/activate, then python tune.py --help"
