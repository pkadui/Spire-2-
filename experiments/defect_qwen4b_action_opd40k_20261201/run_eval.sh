#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
exp="$PWD"
root=$(dirname -- "$exp")
py="$root/.venv/bin/python"
mkdir -p logs cache tmp
exec 9>logs/eval.lock
flock -n 9
trap 'rc=$?; printf "%s\n" "$rc" > logs/eval.exit; if [ "$rc" = 0 ]; then echo complete; else echo failed; fi > logs/eval.status' EXIT
export LD_LIBRARY_PATH="$root/driver${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export XDG_CACHE_HOME="$exp/cache" TMPDIR="$exp/tmp" HF_HOME="$exp/cache/hf"
export TORCH_HOME="$exp/cache/torch" TRITON_CACHE_DIR="$exp/cache/triton" CUDA_CACHE_PATH="$exp/cache/cuda"
export DOTNET_CLI_HOME="$exp/cache/dotnet" DOTNET_CLI_TELEMETRY_OPTOUT=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false

echo waiting_for_training > logs/eval.status
while [ "$(cat logs/train.status)" != complete ]; do
    if [ "$(cat logs/train.status)" = failed ] || ! kill -0 "$(cat logs/train.pid)" 2>/dev/null; then
        echo "The training process ended without a completed 40K checkpoint." >&2
        exit 1
    fi
    sleep 30
done
test "$(cat logs/train.exit)" = 0
test -s training/full/summary.json
exec 8>>"$root/a10_benchmark_50/logs/reason.lock"
flock 8
"$py" -B evaluate_modes.py
