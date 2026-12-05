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
online_pair="${1:-runs/online_mode_run/paired_01111.json}"
run_dir="${2:-runs/ppo-pilot}"
test -s runs/paired_metrics.json
test -s "$online_pair"
"$python" ppo_combat.py --online "$online_pair" --output "$run_dir"
base=$("$python" -c 'import json,sys; print(json.load(open(sys.argv[1]))["selected_arm"])' "$run_dir/summary.json")
common=(--game-version v0.111.1 --seeds 24 --seed-prefix NP --reference "$root/teacher_v130978.pt")
"$python" eval_defect_online.py "${common[@]}" --checkpoint "runs/main-$base" --output "$run_dir/online_distilled.json"
"$python" eval_defect_online.py "${common[@]}" --checkpoint "$run_dir" --output "$run_dir/online_ppo.json"
"$python" offline_metrics.py online_ppo "$run_dir/online_distilled.json" "$run_dir/online_ppo.json" "$run_dir/online_paired.json"
