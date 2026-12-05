#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
out="$PWD"
root=$(dirname -- "$out")
exec 9>>"$out/run.lock"
flock -n 9
finish() {
    rc=$?
    if [ "$rc" = 0 ] && ! test -s "$out/output/summary.json"; then
        echo "Evaluation ended before writing the paired results." >&2
        rc=1
    fi
    printf '%s\n' "$rc" > "$out/exit"
    if [ "$rc" = 0 ]; then echo complete; else echo failed; fi > "$out/status"
    exit "$rc"
}
trap finish EXIT
mkdir -p "$out/cache" "$out/tmp"
export LD_LIBRARY_PATH="$root/driver${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export XDG_CACHE_HOME="$out/cache" TMPDIR="$out/tmp" HF_HOME="$out/cache/hf"
export TORCH_HOME="$out/cache/torch" TRITON_CACHE_DIR="$out/cache/triton" CUDA_CACHE_PATH="$out/cache/cuda"
export DOTNET_CLI_HOME="$out/cache/dotnet" DOTNET_CLI_TELEMETRY_OPTOUT=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
echo waiting_for_gpu > status
exec 8>>"$root/a10_benchmark_50/logs/reason.lock"
flock 8
echo running > status
"$root/.venv/bin/python" -B train.py --rounds 8 --games 16 --parallel 16 --reason-tokens 256 "$@"
