#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
exp=$PWD
root=$(dirname -- "$exp")
mkdir -p logs cache tmp
export LD_LIBRARY_PATH="$root/driver${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export XDG_CACHE_HOME="$exp/cache" TMPDIR="$exp/tmp" HF_HOME="$exp/cache/hf"
export TORCH_HOME="$exp/cache/torch" TRITON_CACHE_DIR="$exp/cache/triton" CUDA_CACHE_PATH="$exp/cache/cuda"
export DOTNET_CLI_HOME="$exp/cache/dotnet" DOTNET_CLI_TELEMETRY_OPTOUT=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
py="$root/.venv/bin/python"
seed=Q4B0000

(cd model && sha256sum -c weights.sha256) > logs/weights_before.log
if [ ! -s smoke/summary.json ]; then
    "$py" -B play_thinking.py --seed "$seed" --output smoke --max-decisions 9 > logs/smoke.log 2>&1
fi
"$py" -c 'import json; d=json.load(open("smoke/summary.json")); assert d["replay_verified"] and d["counts"].get("combat_choices",0)>0 and d["counts"].get("macro_choices",0)>0'
if [ ! -s "thinking_$seed/summary.json" ]; then
    "$py" -B play_thinking.py --seed "$seed" --output "thinking_$seed" > "logs/$seed.log" 2>&1
fi
(cd model && sha256sum -c weights.sha256) > logs/weights_after.log
tar -czf qwen4b_thinking_results.tar.gz "thinking_$seed" smoke/summary.json logs/weights_before.log logs/weights_after.log play_thinking.py
sha256sum qwen4b_thinking_results.tar.gz > qwen4b_thinking_results.sha256
