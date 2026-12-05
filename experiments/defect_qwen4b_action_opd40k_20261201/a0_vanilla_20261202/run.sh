#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
out="$PWD"
root="$(dirname -- "$(dirname -- "$out")")"
exec 9>>"$out/run.lock"
flock -n 9
trap 'rc=$?; printf "%s\n" "$rc" > "$out/exit"; if [ "$rc" = 0 ]; then echo complete; else echo failed; fi > "$out/status"' EXIT
mkdir -p "$out/cache" "$out/tmp"
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS="${1:-4}" OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
export XDG_CACHE_HOME="$out/cache" TMPDIR="$out/tmp" HF_HOME="$out/cache/hf"
export DOTNET_CLI_HOME="$out/cache/dotnet" DOTNET_CLI_TELEMETRY_OPTOUT=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
echo running > status
nice -n 10 "$root/.venv/bin/python" -B run.py --threads "${1:-4}"
