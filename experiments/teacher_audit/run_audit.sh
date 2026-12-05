#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
root=$PWD
audit="$root/teacher_audit"
mkdir -p "$audit/cache" "$audit/tmp" "$audit/logs"
export LD_LIBRARY_PATH="$root/driver${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export XDG_CACHE_HOME="$audit/cache" TMPDIR="$audit/tmp" HF_HOME="$audit/cache/huggingface"
export TORCH_HOME="$audit/cache/torch" CUDA_CACHE_PATH="$audit/cache/cuda"
export DOTNET_CLI_HOME="$audit/cache/dotnet" DOTNET_CLI_TELEMETRY_OPTOUT=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
python="$root/.venv/bin/python"
evaluator=("$python" "$root/eval_defect_online.py" --game-version v0.111.1 --game-dir "$audit/game")
old="$root/teacher_v130978.pt"
best="$audit/student_e_v165018.pt"

case "${1:-}" in
    original)
        "${evaluator[@]}" --reference "$old" --output "$audit/reference_v130978_run_nj.json"
        ;;
    best)
        "${evaluator[@]}" --reference "$best" --output "$audit/reference_student_e_run_nj.json"
        "${evaluator[@]}" --reference "$best" --seeds 16 --seed-prefix FT \
            --output "$audit/reference_student_e_run_ft.json" --trace-dir "$audit/full_run_traces"
        ;;
    students)
        for arm in hard soft; do
            "${evaluator[@]}" --reference "$old" --checkpoint "$root/runs/main-$arm" --output "$audit/online_${arm}_run_nj.json"
        done
        for spec in distilled:main-soft ppo:ppo-pilot; do
            name=${spec%%:*}
            checkpoint=${spec#*:}
            "${evaluator[@]}" --reference "$old" --checkpoint "$root/runs/$checkpoint" --seed-prefix NP --output "$audit/${name}_run_np.json"
        done
        "$python" "$root/offline_metrics.py" online_ppo "$audit/distilled_run_np.json" "$audit/ppo_run_np.json" "$audit/ppo_paired_run_np.json"
        ;;
    *) printf 'Usage: %s original|best|students\n' "$0" >&2; exit 2 ;;
esac
