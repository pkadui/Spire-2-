#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
root=$(dirname -- "$PWD")
previous="$root/defect_qwen4b_effects_20261130"
py="$root/.venv/bin/python"
mkdir -p logs cache tmp
# SSH disconnection does not release this lock; another launcher cannot race this one.
exec 9>queue.lock
flock -n 9 || exit 75
export LD_LIBRARY_PATH="$root/driver${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export XDG_CACHE_HOME="$PWD/cache" HF_HOME="$PWD/cache/hf" TMPDIR="$PWD/tmp"
export TORCH_HOME="$PWD/cache/torch" TRITON_CACHE_DIR="$PWD/cache/triton" CUDA_CACHE_PATH="$PWD/cache/cuda"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
deadline=$(TZ=Asia/Hong_Kong date -d '2026-12-01 05:25:00' +%s)
trap 'echo "$?" > logs/exit' EXIT
say() { printf '%s %s\n' "$(date -Is)" "$*"; }
run() {
    local remaining=$((deadline - $(date +%s)))
    if (( remaining < 30 )); then say "time budget used"; return 124; fi
    timeout -k 15s "${remaining}s" "$@"
}
if [[ ! -s data_report.json ]]; then
    say "preparing label-blind evidence"
    run env CUDA_VISIBLE_DEVICES="" "$py" -B prepare.py > logs/data.log
fi
if [[ ! -s order.json ]]; then
    say "checking tokenizer budgets and shared minibatches"
    run env CUDA_VISIBLE_DEVICES="" "$py" -B paired.py cache > logs/cache.log
fi
say "CPU preparation complete; waiting for the original training and both 12-seed game evaluations"
while [[ ! -s "$previous/logs/queue.exit" ]]; do
    run sleep 30
done
if [[ "$(cat "$previous/logs/queue.exit")" != 0 || ! -s "$previous/eval_trained/summary.json" || ! -s "$previous/eval_baseline/summary.json" ]]; then
    say "previous pipeline did not complete its evaluation; sibling job left untouched"
    exit 2
fi
if [[ ! -s initial.pt ]]; then
    cp -- "$previous/train/adapter.pt" initial.tmp
    mv -- initial.tmp initial.pt
fi
cmp -- initial.pt "$previous/train/adapter.pt"
sha256sum initial.pt > initial.sha256
for stop in 2048 8192; do
    for mode in reason_first action_first; do
        say "fitting $mode through $stop examples"
        run "$py" -B paired.py fit --mode "$mode" --stop "$stop" >> "logs/$mode.fit.log" 2>&1
    done
    for mode in reason_first action_first; do
        if [[ ! -s "$mode/validation_$stop.json" ]]; then
            say "evaluating $mode at $stop"
            run "$py" -B paired.py evaluate --mode "$mode" --stop "$stop" >> "logs/$mode.dev.log" 2>&1
        fi
    done
    run "$py" -B paired.py compare --stop "$stop"
done
say "finished both paired evaluations"
