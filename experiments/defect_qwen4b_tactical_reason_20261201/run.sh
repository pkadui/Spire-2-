#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
root=$(dirname -- "$PWD")
py="$root/.venv/bin/python"
mkdir -p logs cache tmp
exec 9>queue.lock
flock -n 9 || exit 75
trap 'printf "%s\n" "$?" > logs/exit' EXIT
export LD_LIBRARY_PATH="$root/driver${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export XDG_CACHE_HOME="$PWD/cache" TMPDIR="$PWD/tmp" HF_HOME="$PWD/cache/hf"
export TORCH_HOME="$PWD/cache/torch" TRITON_CACHE_DIR="$PWD/cache/triton" CUDA_CACHE_PATH="$PWD/cache/cuda"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
printf '%s %s\n' "$(date -Is)" "smoke training"
if [[ ! -s smoke/manifest.json ]]; then
    "$py" -B build.py --smoke > logs/build_smoke.log 2>&1
fi
if [[ ! -s smoke_fit/summary.json ]]; then
    "$py" -B train.py --smoke > logs/train_smoke.log 2>&1
fi
printf '%s %s\n' "$(date -Is)" "building full branch data"
if [[ ! -s data/manifest.json ]]; then
    "$py" -B build.py > logs/build.log 2>&1
fi
printf '%s %s\n' "$(date -Is)" "training reason-first"
if [[ ! -s run/summary.json ]]; then
    "$py" -B train.py > logs/train.log 2>&1
fi
printf '%s %s\n' "$(date -Is)" "complete"
