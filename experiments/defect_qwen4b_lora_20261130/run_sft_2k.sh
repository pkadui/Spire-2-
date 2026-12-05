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

if [ "${1:-}" = prepare ]; then
    "$py" -B make_sft_data.py
    exit 0
fi
if [ "${1:-}" = smoke ]; then
    "$py" -B train_sft.py --output sft_smoke --epochs 1 --smoke
    exit 0
fi

test -s sft_data/manifest.json && test -s sft_smoke/summary.json
(cd model && sha256sum -c weights.sha256)
if [ ! -s sft_run/summary.json ]; then
    "$py" -B train_sft.py --output sft_run > logs/sft_train.log 2>&1
fi
for seed in Q4B0000 Q4S0001; do
    if [ ! -s "sft_$seed/summary.json" ]; then
        "$py" -B play_base.py --adapter sft_run/adapter.pt --seed "$seed" --output "sft_$seed" > "logs/sft_$seed.log" 2>&1
    fi
done
(cd model && sha256sum -c weights.sha256) > logs/sft_source_check.log
tar -czf qwen4b_sft_2k_results.tar.gz sft_data sft_run/*.json sft_Q4B0000 sft_Q4S0001 logs/sft_source_check.log
sha256sum qwen4b_sft_2k_results.tar.gz > qwen4b_sft_2k_results.sha256
