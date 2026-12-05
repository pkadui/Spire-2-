#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
experiment=$PWD
root=$(dirname -- "$experiment")
py="$root/.venv/bin/python"
mkdir -p cache tmp logs runs
export LD_LIBRARY_PATH="$root/driver${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export XDG_CACHE_HOME="$experiment/cache" TMPDIR="$experiment/tmp" HF_HOME="$experiment/cache/hf"
export TORCH_HOME="$experiment/cache/torch" TRITON_CACHE_DIR="$experiment/cache/triton" CUDA_CACHE_PATH="$experiment/cache/cuda"
export DOTNET_CLI_HOME="$experiment/cache/dotnet" DOTNET_CLI_TELEMETRY_OPTOUT=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
frozen=("$root/qwen3-0.6b/model.safetensors" "$root/defect_clear_20261128/runs/S1/best.pt")

if [ ! -f frozen_weights.sha256 ]; then
    sha256sum "${frozen[@]}" > frozen_weights.sha256
fi
sha256sum -c frozen_weights.sha256

if [ "${1:-}" = smoke ]; then
    "$py" -B build_cases.py --output smoke_cases.json --smoke
    "$py" -B train_reasoning.py --data smoke_cases.json --output runs/smoke --epochs 1 --smoke
    sha256sum -c frozen_weights.sha256
    exit 0
fi

if [ ! -s cases.json ]; then
    "$py" -B build_cases.py --output cases.json --train-per-family 600 > logs/cases.log 2>&1
fi
"$py" -B train_reasoning.py --data cases.json --output runs/main --epochs 2 > logs/fit.log 2>&1
sha256sum -c frozen_weights.sha256 > logs/frozen_weights_check.log
tar -czf reasoning_sft_results.tar.gz cases.json runs/main/summary.json runs/main/sft_generations.json.gz \
    runs/main/original_generations.json.gz logs/cases.log logs/fit.log frozen_weights.sha256 logs/frozen_weights_check.log
sha256sum reasoning_sft_results.tar.gz > reasoning_sft_results.sha256
