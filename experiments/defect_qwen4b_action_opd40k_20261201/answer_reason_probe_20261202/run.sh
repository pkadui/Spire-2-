#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
probe="$PWD"
experiment=$(dirname -- "$probe")
root=$(dirname -- "$experiment")
exec 9>>"$probe/run.lock"
flock -n 9
trap 'rc=$?; printf "%s\n" "$rc" > "$probe/exit"; if [ "$rc" = 0 ]; then echo complete; else echo failed; fi > "$probe/status"' EXIT
export LD_LIBRARY_PATH="$root/driver${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export XDG_CACHE_HOME="$experiment/cache" TMPDIR="$experiment/tmp" HF_HOME="$experiment/cache/hf"
export TORCH_HOME="$experiment/cache/torch" TRITON_CACHE_DIR="$experiment/cache/triton" CUDA_CACHE_PATH="$experiment/cache/cuda"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
echo waiting_for_gpu > status
exec 8>>"$root/a10_benchmark_50/logs/reason.lock"
flock 8
echo running > status
"$root/.venv/bin/python" -B run_probe.py
