#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
exp="$PWD"
root=$(dirname -- "$exp")
py="$root/.venv/bin/python"
export LD_LIBRARY_PATH="$root/driver${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export XDG_CACHE_HOME="$exp/cache" TMPDIR="$exp/tmp" HF_HOME="$exp/cache/hf"
export TORCH_HOME="$exp/cache/torch" TRITON_CACHE_DIR="$exp/cache/triton" CUDA_CACHE_PATH="$exp/cache/cuda"
export DOTNET_CLI_HOME="$exp/cache/dotnet" DOTNET_CLI_TELEMETRY_OPTOUT=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
exec 9>logs/train.lock
flock -n 9
trap 'rc=$?; printf "%s\n" "$rc" > logs/train.exit; if [ "$rc" = 0 ]; then echo complete; else echo failed; fi > logs/train.status' EXIT
echo waiting_for_collection > logs/train.status
exec 8>>"$root/a10_benchmark_50/logs/reason.lock"
flock 8
test "$(cat logs/collect.exit)" = 0
test -s on_policy/summary.json
echo building > logs/train.status
if [ ! -s data/smoke/manifest.json ]; then "$py" -B train.py build --smoke; fi
if [ ! -s data/full/manifest.json ]; then
    rc=0
    "$py" -B train.py build || rc=$?
    if [ "$rc" = 78 ]; then
        echo collecting_extra > logs/train.status
        "$py" -B collect.py --target 50000 --parallel 16
        echo building > logs/train.status
        "$py" -B train.py build
    elif [ "$rc" != 0 ]; then
        exit "$rc"
    fi
fi
echo training_smoke > logs/train.status
if [ ! -s training/smoke/summary.json ]; then "$py" -B train.py train --smoke; fi
echo training > logs/train.status
if [ ! -s training/full/summary.json ]; then "$py" -B train.py train; fi
