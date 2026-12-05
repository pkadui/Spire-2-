#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
output="$PWD"
benchmark=$(dirname -- "$output")
project=$(dirname -- "$benchmark")
exec 9>"$output/logs/run.lock"
flock -n 9 || exit 75
trap 'rc=$?; printf "%s\n" "$rc" > "$output/logs/exit"; if [ "$rc" = 0 ]; then echo complete; else echo failed; fi > "$output/logs/status"' EXIT
mkdir -p "$output/cache" "$output/tmp"
export LD_LIBRARY_PATH="$project/driver${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PYTHONPATH="$benchmark${PYTHONPATH:+:$PYTHONPATH}"
export XDG_CACHE_HOME="$output/cache" TMPDIR="$output/tmp" HF_HOME="$output/cache/hf"
export TORCH_HOME="$output/cache/torch" TRITON_CACHE_DIR="$output/cache/triton" CUDA_CACHE_PATH="$output/cache/cuda"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
echo queued > "$output/logs/status"
date -Is
printf '%s\n' "Waiting for existing GPU jobs on the benchmark lock (256 tokens, 16 concurrent games, two weights)."
exec 8>>"$benchmark/logs/reason.lock"
flock 8
echo running > "$output/logs/status"
date -Is
"$project/.venv/bin/python" -B "$output/reason_benchmark.py" --reason-token-limit 256 --parallel 16 --retry-incomplete
