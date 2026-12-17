#!/bin/bash
# Run just one three-update audit. run.sh serializes pinned host allocations.
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p logs results
gpu=${1:?GPU index}
mode=${2:?raw, stream, local, control, flow, rows, stay, localstay, or ffn}
label=${3:?new unique label}
# Historical measurements used wide on the 4070 Ti SUPER and shared on the 5060 Ti.
[[ "$gpu" =~ ^[01]$ ]]
export MOSS_BWD="${MOSS_BWD:-auto}"
[[ "$(awk '/^MemAvailable:/{print int($2/1024)}' /proc/meminfo)" -gt 56500 ]]
export MOSS_ROUTE=b MOSS_CODEC=tile128 MOSS_QKV=mixed MOSS_ALL_QKV=1 MOSS_FUSE_QK=1
export MOSS_LIMIT=13600 MOSS_RAM=32768 MOSS_PROJ=off MOSS_QK_PRIORITY=0 MOSS_INLINE=1
export MOSS_KEEP=4096 MOSS_FLASH=42 MOSS_WORKSPACE=22
export MOSS_PIPELINE=0 MOSS_PACK_ROTARY=0 MOSS_FFN_PACKETS=0
export MOSS_WEIGHT_CARRY=0 MOSS_WEIGHT_STAY=0
if [[ "$mode" == stay || "$mode" == localstay ]]; then
    export MOSS_WEIGHT_CARRY=13 MOSS_WEIGHT_STAY=2
fi
# Keep the existing flow invocation with an explicit row count reproducible.
if [[ "$mode" != flow && "$mode" != rows ]]; then export MOSS_PROJECTION_ROWS=0; fi
case "$mode" in
  raw|stream)
    # Keep all 42 attention results. Replay Q/K/V by recomputing the frozen
    # GEMMs, with the same placement for both transport formats.
    if [[ "$mode" == raw ]]; then export MOSS_ROUTE=r; fi
    export MOSS_QKV=off MOSS_ALL_QKV=0 MOSS_FUSE_QK=0 MOSS_INLINE=0 ;;
  local|localstay)
    # Pay for local QKV only with actual savings on resident block inputs.
    # Keep weight, X and attention transfers identical to the stream run.
    export MOSS_QKV=vram MOSS_ALL_QKV=0 MOSS_PIPELINE=1 MOSS_PACK_ROTARY=1 ;;
  flow) export MOSS_PIPELINE=1 MOSS_PACK_ROTARY=1 ;;
  rows|stay) export MOSS_PIPELINE=1 MOSS_PACK_ROTARY=1 MOSS_PROJECTION_ROWS=2048 ;;
  control) ;;
  ffn) export MOSS_FFN_PACKETS=1 ;;
  *) exit 2 ;;
esac
bash run.sh "$gpu" uhd_tiled boost 40 "$label" --audit 3
nvidia-smi -i "$gpu" --query-gpu=name,temperature.gpu,memory.used --format=csv
