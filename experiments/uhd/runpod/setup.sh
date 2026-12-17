#!/bin/bash
# One-time setup on a RunPod pod: venv, author's pinned stack, kernel, models.
# Follows experiments/uhd/RUN.md. Safe to re-run; finished steps are skipped.
set -euo pipefail
cd "$(dirname "$0")/.."   # experiments/uhd
MODELS="${MOSS_MODELS:-/workspace/models}"
GPU="${MOSS_GPU:-0}"
mkdir -p logs

driver=$(nvidia-smi -i "$GPU" --query-gpu=driver_version --format=csv,noheader | cut -d. -f1)
if (( driver < 580 )); then
    echo "warning: driver $driver may be too old for PyTorch CUDA 13.0 (needs 580+). Pick another pod image/host." >&2
fi

if ! command -v uv >/dev/null; then
    curl -LsSf https://astral.sh/uv/install.sh | sh
    export PATH="$HOME/.local/bin:$PATH"
fi

# Python 3.12, as verified by the author.
if [[ ! -x .venv/bin/python ]]; then
    uv venv --python 3.12 --seed .venv
fi
source .venv/bin/activate
python -m pip install -U pip setuptools wheel
[[ -d .runtime ]] || python bootstrap.py
python -m pip install torch==2.14.0 torchvision==0.29.0 --index-url https://download.pytorch.org/whl/cu130
python -m pip install triton==3.8.0
(cd .runtime/stock && python -m pip install -r requirements.txt)

# Unit tests from RUN.md. A failure is reported but does not stop setup.
python -m unittest discover -s . -p 'test_*.py' >logs/setup_tests.log 2>&1 \
    && echo "unit tests passed" \
    || echo "warning: some unit tests failed, see experiments/uhd/logs/setup_tests.log" >&2

# Custom attention backward. Without nvcc (CUDA 13) training falls back to
# PyTorch's backward; runpod/train.sh then adds --native-backward.
if [[ ! -f rs_moss/build/kv.so ]]; then
    if command -v nvcc >/dev/null; then
        python build_kernel.py || echo "warning: kernel build failed, using native backward" >&2
    else
        echo "note: nvcc not found, skipping kernel build (native backward)" >&2
    fi
fi

# Same files and layout as the author's runs (Comfy-Org repack + official tokenizer).
mkdir -p "$MODELS"
need=()
for f in diffusion_models/moss_image_base_bf16.safetensors \
         text_encoders/qwen3.5_9b_int8_convrot.safetensors \
         vae/flux2-vae.safetensors; do
    [[ -f "$MODELS/$f" ]] || need+=("$f")
done
if (( ${#need[@]} )); then
    uvx --from huggingface_hub hf download Comfy-Org/MOSS-Image "${need[@]}" --local-dir "$MODELS"
fi
if [[ ! -f "$MODELS/tokenizer/tokenizer_config.json" ]]; then
    uvx --from huggingface_hub hf download OpenMOSS-Team/MOSS-Image-Base --include 'tokenizer/*' --local-dir "$MODELS"
fi

CUDA_VISIBLE_DEVICES=$(nvidia-smi -i "$GPU" --query-gpu=uuid --format=csv,noheader) \
CUBLAS_WORKSPACE_CONFIG=:4096:8 python -m rs_moss.preflight | tee logs/preflight.json
echo "setup done. Next: runpod/train.sh <run-name> --audit 5"
