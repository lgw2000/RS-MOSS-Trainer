#!/bin/bash
# Long single-GPU 4K LoRA training. Unlike the author's measurement runner
# (run.sh: 1,700 s timeout, fixed test datasets) this runs until the last epoch.
#
#   runpod/train.sh <run-name> [extra train.py options]
#
# Later options override the defaults below, e.g. --rank 256 or --lr 5e-5.
# Defaults: text outputs cached, latents encoded each step, 4 loader workers,
# LoRA + resumable state every 2,500 updates (two latest states kept).
# MOSS_GPUS=2 trains on two GPUs of the pod (one process per GPU, batches split).
set -euo pipefail
cd "$(dirname "$0")/.."   # experiments/uhd
label=${1:?usage: runpod/train.sh <run-name> [train.py options]}
shift
[[ "$label" =~ ^[A-Za-z0-9_.-]+$ ]] || { echo "run name: letters, digits, _ . - only" >&2; exit 2; }
source .venv/bin/activate

M="${MOSS_MODELS:-/workspace/models}"
RUNS="${MOSS_RUNS:-/workspace/runs}"
GPU="${MOSS_GPU:-0}"
out="$RUNS/$label"
[[ ! -e "$out" ]] || { echo "$out already exists, choose a new run name" >&2; exit 2; }
mkdir -p "$RUNS" logs

# Dataset: an existing TOML, or one generated from MOSS_DATA (folders, ":N" = repeats).
if [[ -n "${MOSS_DATASET:-}" ]]; then
    toml="$MOSS_DATASET"
else
    toml="$RUNS/$label.toml"
    read -r -a dirs <<<"${MOSS_DATA:-/workspace/data}"
    python runpod/make_dataset.py "$toml" "${dirs[@]}"
fi

GPUS="${MOSS_GPUS:-1}"
[[ "$GPUS" =~ ^[1-8]$ ]] || { echo "MOSS_GPUS must be 1-8" >&2; exit 2; }
ids=$(seq -s, "$GPU" $((GPU + GPUS - 1)))
export CUDA_VISIBLE_DEVICES=$(nvidia-smi -i "$ids" --query-gpu=uuid --format=csv,noheader | paste -sd, -)
(( $(tr ',' '\n' <<<"$CUDA_VISIBLE_DEVICES" | grep -c '^GPU-') == GPUS )) || { echo "need $GPUS GPUs from index $GPU" >&2; exit 2; }
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTHONHASHSEED=42
export PYTORCH_ALLOC_CONF=expandable_segments:True TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-$PWD/.triton}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 WANDB_DISABLED=true TOKENIZERS_PARALLELISM=false
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS="${OMP_NUM_THREADS:-3}"   # author used 3

# Author's low-memory encoder, automatic backward and routing. The author tiled the
# 4K VAE encode (1280/192) only to fit 16 GB cards; tiles change the latents, so a
# large GPU encodes the full frame. Set MOSS_TILE=1280 to use the author's tiling.
export MOSS_TILE="${MOSS_TILE:-}" MOSS_OVERLAP="${MOSS_OVERLAP:-192}" MOSS_LIGHT_VAE="${MOSS_LIGHT_VAE:-1}"
export MOSS_BWD="${MOSS_BWD:-auto}" MOSS_ROUTE="${MOSS_ROUTE:-auto}"

# Large-GPU changes. The author's 13,600 MiB planning limit, 40 swapped blocks and
# 4 GiB of GPU-held block inputs were for 16 GB cards.
total=$(nvidia-smi -i "$GPU" --query-gpu=memory.total --format=csv,noheader,nounits)   # per GPU
export MOSS_LIMIT="${MOSS_LIMIT:-$((total - 6144))}"   # leave 6 GiB outside PyTorch
export MOSS_SWAP="${MOSS_SWAP:-2}"                     # boost accepts 2..40
export MOSS_KEEP="${MOSS_KEEP:-16384}"                 # keep all 42 block inputs on GPU at 4K

extra=()
[[ -f rs_moss/build/kv.so ]] || extra+=(--native-backward)
audit=0
for arg in "$@"; do [[ "$arg" == --audit* || "$arg" == --max-steps* ]] && audit=1; done   # short runs: no saves
(( audit )) || extra+=(--save-state --save-every-n-steps "${MOSS_SAVE_STEPS:-2500}" --step-states)
[[ "${MOSS_LATENT_CACHE:-0}" == 1 ]] || extra+=(--no-latent-cache)
extra+=(--loader-workers "${MOSS_WORKERS:-4}")

if (( GPUS > 1 )); then
    run=(python -m torch.distributed.run --standalone --nproc_per_node "$GPUS" train.py)
else
    run=(python -Bu train.py)
fi
echo "start $label $(date '+%F %T') gpus=$GPUS limit=${MOSS_LIMIT}MiB swap=$MOSS_SWAP keep=${MOSS_KEEP}MiB tile=${MOSS_TILE:-off} dataset=$toml"
"${run[@]}" --mode boost \
    --dit "$M/diffusion_models/moss_image_base_bf16.safetensors" \
    --text-encoder "$M/text_encoders/qwen3.5_9b_int8_convrot.safetensors" \
    --vae "$M/vae/flux2-vae.safetensors" \
    --tokenizer "${MOSS_TOKENIZER:-$M/tokenizer}" \
    --dataset "$toml" --output "$out" \
    --rank "${MOSS_RANK:-512}" --lr "${MOSS_LR:-1e-4}" --epochs "${MOSS_EPOCHS:-1}" \
    "${extra[@]}" "$@" 2>&1 | tee "logs/$label.log"
