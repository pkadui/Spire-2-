#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
exp="$PWD"
root=$(dirname -- "$exp")
py="$root/.venv/bin/python"
mkdir -p "$exp/cache" "$exp/tmp"
export LD_LIBRARY_PATH="$root/driver${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export XDG_CACHE_HOME="$exp/cache" TMPDIR="$exp/tmp" HF_HOME="$exp/cache/hf"
export TORCH_HOME="$exp/cache/torch" TRITON_CACHE_DIR="$exp/cache/triton" CUDA_CACHE_PATH="$exp/cache/cuda"
export DOTNET_CLI_HOME="$exp/cache/dotnet" DOTNET_CLI_TELEMETRY_OPTOUT=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
exec 8>>"$root/a10_benchmark_50/logs/reason.lock"
flock 8
trap 'rc=$?; printf "%s\n" "$rc" > logs/collect.exit; if [ "$rc" = 0 ]; then echo complete; else echo failed; fi > logs/collect.status' EXIT
echo smoke > logs/collect.status
if [ ! -s collect_smoke/summary.json ]; then
    "$py" -B collect.py --smoke --parallel 2
fi
echo collecting > logs/collect.status
"$py" -B collect.py --target 44000 --parallel 16
