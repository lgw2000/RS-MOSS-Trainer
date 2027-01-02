#!/bin/bash
set -eu
cd "$(dirname "$0")"
mkdir -p logs results
exec 9>>logs/run.lock  # The lock of run.sh
flock -w 1200 9
export CUDA_VISIBLE_DEVICES=$(nvidia-smi -i 0 --query-gpu=uuid --format=csv,noheader)
[[ "$CUDA_VISIBLE_DEVICES" == GPU-* && "$CUDA_VISIBLE_DEVICES" != *$'\n'* ]]
export CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTORCH_ALLOC_CONF=expandable_segments:True
export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-$PWD/.triton}" OMP_NUM_THREADS=3 MKL_NUM_THREADS=3
export HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
(( $(awk '/^MemAvailable:/{print int($2/1024)}' /proc/meminfo) > 10000 ))
(( $(nvidia-smi -i 0 --query-gpu=memory.free --format=csv,noheader,nounits) > 13800 ))
P="${MOSS_PYTHON:-python}"
M="${MOSS_MODELS:-$PWD/models}"
"$P" -Bu verify_device.py "$M/vae/flux2-vae.safetensors" >logs/verify_device.log 2>&1 || { tail -c 1200 logs/verify_device.log; exit 1; }
tail -3 logs/verify_device.log
