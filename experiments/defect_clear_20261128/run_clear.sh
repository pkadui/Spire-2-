#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
exp=$PWD
root=$(dirname -- "$exp")
python="$root/.venv/bin/python"
base="$root/qwen_transfer_20261128/runs/no-rules-10000/best.pt"
mkdir -p cache tmp logs runs online
export LD_LIBRARY_PATH="$root/driver${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export XDG_CACHE_HOME="$exp/cache" TMPDIR="$exp/tmp" HF_HOME="$exp/cache/hf"
export TORCH_HOME="$exp/cache/torch" TRITON_CACHE_DIR="$exp/cache/triton" CUDA_CACHE_PATH="$exp/cache/cuda"
export DOTNET_CLI_HOME="$exp/cache/dotnet" DOTNET_CLI_TELEMETRY_OPTOUT=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1

stage() {
    local name=$1 init=$2 teacher=$3 student=$4 lr=$5
    shift 5
    local dataset="data-$name" run="runs/$name"
    if [ ! -s "$dataset/manifest.json" ]; then
        "$python" -B prepare_clear.py --game game --output "$dataset" --teacher-budget "$teacher" \
            --rollout-budget "$student" --rollouts "$@" > "logs/$name-data.log" 2>&1
    fi
    if [ ! -s "$run/summary.json" ]; then
        "$python" -B fit_clear.py --init "$init" --data "$dataset" --output "$run" --lr "$lr" \
            > "logs/$name-train.log" 2>&1
    fi
    if [ ! -s "online/$name.json" ]; then
        "$python" -B clear_runs.py --checkpoint "$run/best.pt" --seeds 96 --parallel 8 \
            --seed-prefix "QE$name" --output "online/$name.json" --wins-dir "online/wins-$name" \
            > "logs/$name-eval.log" 2>&1
    fi
}

label() {
    local name=$1 init=$2 count=$3 mix=$4
    if [ ! -s "online/labels-$name.json" ]; then
        "$python" -B clear_runs.py --checkpoint "$init" --seeds "$count" --parallel 8 \
            --seed-prefix "QD$name" --output "online/labels-$name.json" --trace-dir "rollouts-$name" \
            --teacher-mix "$mix" > "logs/$name-label.log" 2>&1
    fi
}

accept() {
    local trace
    for trace in "online/wins-$1/"*.json; do
        [ -f "$trace" ] || continue
        if [ -s verified_clear.json ] || "$python" -B clear_runs.py --replay "$trace" --output verified_clear.json; then
            return 0
        fi
    done
    return 1
}

if [ "${1:-}" = smoke ]; then
    "$python" -B clear_runs.py --checkpoint "$base" --seeds 2 --parallel 2 --max-decisions 64 \
        --seed-prefix QS --output online/smoke.json --trace-dir smoke-traces
    exit 0
fi

stage S1 "$base" 38000 1 0.000015
if accept S1; then exit 0; fi

label A1 runs/S1/best.pt 96 0
stage S2 runs/S1/best.pt 32000 16000 0.00001 rollouts-A1
if accept S2; then exit 0; fi

label A2 runs/S2/best.pt 112 0.12
stage S3 runs/S2/best.pt 30000 23000 0.000008 rollouts-A1 rollouts-A2
if accept S3; then exit 0; fi

label A3 runs/S3/best.pt 128 0.08
stage S4 runs/S3/best.pt 27000 28000 0.000006 rollouts-A1 rollouts-A2 rollouts-A3
if accept S4; then exit 0; fi

printf '%s\n' 'Four stages completed without a verified clear.' > no_clear_yet.txt
