#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
exp=$PWD
root=$(dirname -- "$exp")
py="$root/.venv/bin/python"
previous="$root/defect_qwen4b_lora_20261130_20k"
mkdir -p logs cache tmp
export LD_LIBRARY_PATH="$root/driver${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export XDG_CACHE_HOME="$exp/cache" TMPDIR="$exp/tmp" HF_HOME="$exp/cache/hf"
export TORCH_HOME="$exp/cache/torch" TRITON_CACHE_DIR="$exp/cache/triton" CUDA_CACHE_PATH="$exp/cache/cuda"
export DOTNET_CLI_HOME="$exp/cache/dotnet" DOTNET_CLI_TELEMETRY_OPTOUT=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
sha256sum "$previous/sft_run/adapter.pt" > logs/source.sha256

if [ ! -s teacher.jsonl.gz ]; then
    "$py" -B dataset.py teacher > logs/teacher.log 2>&1 &
    teacher_pid=$!
fi
if [ ! -s on_policy/summary.json ]; then
    "$py" -B rollout.py --output on_policy --collect 20000 > logs/collect.log 2>&1
fi
if [ -n "${teacher_pid:-}" ]; then
    wait "$teacher_pid"
fi
if [ ! -s manifest.json ]; then
    "$py" -B dataset.py assemble > logs/assemble.log 2>&1
fi
if [ ! -s train_check/summary.json ]; then
    "$py" -B train_opd.py --output train_check --smoke > logs/check.log 2>&1
fi
if [ ! -s train/summary.json ]; then
    "$py" -B train_opd.py --output train > logs/train.log 2>&1
fi
if [ ! -s eval_baseline/summary.json ]; then
    "$py" -B rollout.py --output eval_baseline --parallel 12 > logs/eval_baseline.log 2>&1
fi
if [ ! -s eval_trained/summary.json ]; then
    "$py" -B rollout.py --output eval_trained --adapter "$exp/train/adapter.pt" --action-first --parallel 12 \
        > logs/eval_trained.log 2>&1
fi
sha256sum -c logs/source.sha256 > logs/source_check.log
tar -czf qwen4b_opd_results.tar.gz manifest.json branches.json train/summary.json eval_baseline eval_trained logs/source_check.log
sha256sum qwen4b_opd_results.tar.gz > qwen4b_opd_results.sha256
