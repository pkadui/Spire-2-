#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
job="$PWD"
root=$(dirname -- "$(dirname -- "$job")")
exec 9>>run.lock
flock -n 9
trap 'rc=$?; if [ "$rc" = 0 ] && test -s output/summary.json; then echo complete; else echo failed; fi > status' EXIT
mkdir -p cache tmp
export LD_LIBRARY_PATH="$root/driver${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export XDG_CACHE_HOME="$job/cache" TMPDIR="$job/tmp" HF_HOME="$job/cache/hf"
export TORCH_HOME="$job/cache/torch" TRITON_CACHE_DIR="$job/cache/triton" CUDA_CACHE_PATH="$job/cache/cuda"
export DOTNET_CLI_HOME="$job/cache/dotnet" DOTNET_CLI_TELEMETRY_OPTOUT=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
echo waiting_for_gpu > status
exec 8>>"$root/a10_benchmark_50/logs/reason.lock"
flock 8
echo running > status
"$root/.venv/bin/python" -B replay.py
