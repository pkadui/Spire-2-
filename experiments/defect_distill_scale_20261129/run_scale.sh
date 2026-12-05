#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
exp=$PWD
root=$(dirname -- "$exp")
py="$root/.venv/bin/python"
s1="$root/defect_clear_20261128/runs/S1/best.pt"
baseline="$root/defect_clear_20261128/online/S1.json"
fit="$root/defect_clear_20261128/fit_clear.py"
mkdir -p logs cache tmp runs online
export LD_LIBRARY_PATH="$root/driver${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export XDG_CACHE_HOME="$exp/cache" TMPDIR="$exp/tmp" HF_HOME="$exp/cache/hf"
export TORCH_HOME="$exp/cache/torch" TRITON_CACHE_DIR="$exp/cache/triton" CUDA_CACHE_PATH="$exp/cache/cuda"
export DOTNET_CLI_HOME="$exp/cache/dotnet" DOTNET_CLI_TELEMETRY_OPTOUT=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1

if [ "${1:-}" = smoke ]; then
    "$py" -B collect_teacher.py --seeds 8 --parallel 4 --seed-prefix SGS --output teacher-smoke --check-cpu
    exit 0
fi

if [ ! -f starting_weights.sha256 ]; then
    sha256sum "$s1" "$root/qwen3-0.6b/model.safetensors" > starting_weights.sha256
fi
sha256sum -c starting_weights.sha256
if [ ! -s teacher/summary.json ]; then
    "$py" -B collect_teacher.py --seeds 512 --parallel 20 --seed-prefix SGT --output teacher --check-cpu \
        > logs/teacher.log 2>&1
fi
if [ ! -s batches/manifest.json ]; then
    "$py" -B prepare_batches.py --traces teacher --game game --output batches > logs/batches.log 2>&1
fi
champion="$s1"
for i in 1 2 3; do
    name="stage$i"
    lr=0.000015
    if [ "$i" = 2 ]; then lr=0.000011; fi
    if [ "$i" = 3 ]; then lr=0.000008; fi
    if [ ! -s "runs/$name/summary.json" ]; then
        "$py" -B "$fit" --init "$champion" --data "batches/$name" --output "runs/$name" \
            --lr "$lr" --validate-every 2500 > "logs/$name-train.log" 2>&1
    fi
    if [ ! -s "online/$name.json" ]; then
        "$py" -B evaluate_stage.py --checkpoint "runs/$name/best.pt" --seeds 96 --parallel 8 \
            --seed-prefix QES1 --output "online/$name.json" > "logs/$name-eval.log" 2>&1
    fi
    champion=$("$py" -B select_champion.py --s1 "$s1" --baseline "$baseline" --report champion.json)
    if "$py" -B -c 'import json; raise SystemExit(0 if json.load(open("champion.json"))["selected"]["wins"] >= 58 else 1)'; then
        break
    fi
done
if [ ! -s online/independent.json ]; then
    "$py" -B evaluate_stage.py --checkpoint "$champion" --seeds 192 --parallel 8 --seed-prefix SFE \
        --output online/independent.json --wins-dir online/independent-wins > logs/independent.log 2>&1
fi
shopt -s nullglob
wins=(online/independent-wins/*.json)
if (( ${#wins[@]} > 0 )) && [ ! -s online/verified_independent_clear.json ]; then
    "$py" -B evaluate_stage.py --replay "${wins[0]}" --output online/verified_independent_clear.json \
        > logs/independent-replay.log 2>&1
fi
sha256sum -c starting_weights.sha256 > logs/starting_weights_check.log
tar -czf distill_scale_results.tar.gz champion.json teacher/summary.json batches/manifest.json \
    runs/*/summary.json online/*.json online/independent-wins starting_weights.sha256 logs/starting_weights_check.log
sha256sum distill_scale_results.tar.gz > distill_scale_results.sha256
