#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
exp=$PWD
root=$(dirname -- "$exp")
py="$root/.venv/bin/python"
initial="$root/defect_qwen4b_lora_20261130/sft_run/adapter.pt"
mkdir -p logs cache tmp
export LD_LIBRARY_PATH="$root/driver${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export XDG_CACHE_HOME="$exp/cache" TMPDIR="$exp/tmp" HF_HOME="$exp/cache/hf"
export TORCH_HOME="$exp/cache/torch" TRITON_CACHE_DIR="$exp/cache/triton" CUDA_CACHE_PATH="$exp/cache/cuda"
export DOTNET_CLI_HOME="$exp/cache/dotnet" DOTNET_CLI_TELEMETRY_OPTOUT=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1

case "${1:-}" in
    prepare)
        "$py" -B build_sft_20k.py
        exit 0
        ;;
    smoke)
        "$py" -B train_sft.py --init-adapter "$initial" --output sft_smoke --epochs 1 --smoke
        exit 0
        ;;
esac

test -s sft_data/manifest.json
test -s sft_smoke/summary.json
(cd model && sha256sum -c weights.sha256)
sha256sum "$initial" > logs/initial_adapter.sha256
if [ ! -s sft_run/summary.json ]; then
    "$py" -B train_sft.py --init-adapter "$initial" --output sft_run > logs/sft_train.log 2>&1
fi
sha256sum -c logs/initial_adapter.sha256
for seed in Q4B0000 Q4S0001 Q4S0002 Q4S0003; do
    if [ ! -s "sft_$seed/summary.json" ]; then
        "$py" -B play_base.py --adapter sft_run/adapter.pt --seed "$seed" --output "sft_$seed" > "logs/sft_$seed.log" 2>&1
    fi
done
(cd model && sha256sum -c weights.sha256) > logs/source_check.log
tar -czf qwen4b_sft_20k_results.tar.gz sft_data/manifest.json sft_data/examples.json sft_run/*.json \
    sft_Q4B0000 sft_Q4S0001 sft_Q4S0002 sft_Q4S0003 logs/source_check.log logs/sft_train.log logs/initial_adapter.sha256
sha256sum qwen4b_sft_20k_results.tar.gz > qwen4b_sft_20k_results.sha256
