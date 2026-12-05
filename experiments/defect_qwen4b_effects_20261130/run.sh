#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
exp=$PWD
root=$(dirname -- "$exp")
py="$root/.venv/bin/python"
mkdir -p logs cache tmp
export LD_LIBRARY_PATH="$root/driver${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export XDG_CACHE_HOME="$exp/cache" TMPDIR="$exp/tmp" HF_HOME="$exp/cache/hf"
export TORCH_HOME="$exp/cache/torch" TRITON_CACHE_DIR="$exp/cache/triton" CUDA_CACHE_PATH="$exp/cache/cuda"
export DOTNET_CLI_HOME="$exp/cache/dotnet" DOTNET_CLI_TELEMETRY_OPTOUT=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
sha256sum source_adapter.pt > logs/source.sha256
cmp -- source_adapter.pt "$root/defect_qwen4b_lora_20261130_20k/sft_run/adapter.pt"
if [ ! -s mechanics_check.json ]; then
    "$py" -B effect_data.py --check > logs/mechanics.log 2>&1
fi
if [ ! -s manifest.json ]; then
    "$py" -B effect_data.py > logs/data.log 2>&1
fi
if [ ! -s event_audit.json ]; then
    "$py" -B refresh_events.py > logs/events.log 2>&1
fi
if [ ! -s train_check/summary.json ]; then
    "$py" -B train_opd.py --output train_check --smoke > logs/check.log 2>&1
fi
if [ ! -s train/summary.json ]; then
    "$py" -B train_opd.py --output train > logs/train.log 2>&1
fi
if [ ! -s eval_baseline/summary.json ]; then
    "$py" -B rollout.py --output eval_baseline --parallel 12 --effects > logs/eval_baseline.log 2>&1
fi
if [ ! -s eval_trained/summary.json ]; then
    "$py" -B rollout.py --output eval_trained --adapter "$exp/train/adapter.pt" --action-first --parallel 12 --effects > logs/eval_trained.log 2>&1
fi
sha256sum -c logs/source.sha256 > logs/source_check.log
tar -czf qwen4b_effects_results.tar.gz manifest.json examples.json mechanics_check.json event_audit.json train/summary.json eval_baseline eval_trained logs/source_check.log
sha256sum qwen4b_effects_results.tar.gz > qwen4b_effects_results.sha256
