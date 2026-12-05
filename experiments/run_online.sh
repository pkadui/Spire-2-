#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
root=$PWD
export LD_LIBRARY_PATH="$root/driver${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export XDG_CACHE_HOME="$root/cache" TMPDIR="$root/tmp" HF_HOME="$root/cache/huggingface"
export TORCH_HOME="$root/cache/torch" CUDA_CACHE_PATH="$root/cache/cuda"
export DOTNET_CLI_HOME="$root/cache/dotnet" STS2_GAME_DIR="$root/game_v01111"
export DOTNET_CLI_TELEMETRY_OPTOUT=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1

python="$root/.venv/bin/python"
result_dir="$root/runs/online_mode_run"
mkdir -p "$result_dir"
common=(--game-version v0.111.1 --seeds 24 --reference "$root/teacher_v130978.pt")
for arm in hard soft; do
    test -s "$root/runs/main-$arm/reloaded_dev_metrics.json"
done

if ! test -s "$result_dir/reference_01111.json"; then
    "$python" eval_defect_online.py "${common[@]}" --output "$result_dir/reference_01111.json"
fi
for arm in hard soft; do
    if ! test -s "$result_dir/${arm}_01111.json"; then
        "$python" eval_defect_online.py "${common[@]}" --checkpoint "runs/main-$arm" --output "$result_dir/${arm}_01111.json"
    fi
done
"$python" offline_metrics.py online "$result_dir/hard_01111.json" "$result_dir/soft_01111.json" \
    "$result_dir/reference_01111.json" "$result_dir/paired_01111.json"
