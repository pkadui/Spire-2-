#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
exp=$PWD
root=$(dirname -- "$exp")
py="$root/.venv/bin/python"
start="$root/defect_opd_formal_20261129/round4/opd-fit/best.pt"
mkdir -p logs cache tmp online
export LD_LIBRARY_PATH="$root/driver${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export XDG_CACHE_HOME="$exp/cache" TMPDIR="$exp/tmp" HF_HOME="$exp/cache/hf"
export TORCH_HOME="$exp/cache/torch" TRITON_CACHE_DIR="$exp/cache/triton" CUDA_CACHE_PATH="$exp/cache/cuda"
export DOTNET_CLI_HOME="$exp/cache/dotnet" DOTNET_CLI_TELEMETRY_OPTOUT=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1

if [ "${1:-}" = smoke ]; then
    "$py" -B train_ppo.py --initial "$start" --output smoke --smoke --updates 1 --episodes 4 \
        --parallel 4 --epochs 1 --seed-prefix PPS
    "$py" -B evaluate_ppo.py --checkpoint "$exp/smoke/update001.pt" --output smoke/reloaded.json \
        --seeds 2 --parallel 2 --seed-prefix PPE
    exit 0
fi

test -s smoke/reloaded.json
if [ ! -s source.sha256 ]; then sha256sum "$start" > source.sha256; fi
sha256sum -c source.sha256
if [ ! -s train/summary.json ]; then
    "$py" -B train_ppo.py --initial "$start" --output train > logs/train.log 2>&1
fi
for arm in opd update008 update016 update024; do
    checkpoint="$start"
    if [ "$arm" != opd ]; then checkpoint="$exp/train/$arm.pt"; fi
    if [ ! -s "online/dev-$arm.json" ]; then
        "$py" -B evaluate_ppo.py --checkpoint "$checkpoint" --output "online/dev-$arm.json" \
            --seeds 64 --parallel 12 --seed-prefix PPD > "logs/dev-$arm.log" 2>&1
    fi
done
selected=$("$py" -B report_ppo.py --select)
for arm in opd ppo; do
    checkpoint="$start"
    if [ "$arm" = ppo ]; then checkpoint="$exp/train/$selected.pt"; fi
    if [ ! -s "online/test-$arm.json" ]; then
        "$py" -B evaluate_ppo.py --checkpoint "$checkpoint" --output "online/test-$arm.json" \
            --seeds 192 --parallel 12 --seed-prefix PPF --wins-dir "online/test-$arm-wins" > "logs/test-$arm.log" 2>&1
    fi
done
"$py" -B report_ppo.py
sha256sum -c source.sha256 > logs/source-check.log
tar -czf ppo_long_results.tar.gz report.json selection.json source.sha256 logs/source-check.log train/summary.json online
sha256sum ppo_long_results.tar.gz > ppo_long_results.sha256
