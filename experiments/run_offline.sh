#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
root=$PWD
mkdir -p "$root/cache" "$root/tmp" "$root/logs" "$root/runs"
export LD_LIBRARY_PATH="$root/driver${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export XDG_CACHE_HOME="$root/cache" TMPDIR="$root/tmp" HF_HOME="$root/cache/huggingface"
export TORCH_HOME="$root/cache/torch" TRITON_CACHE_DIR="$root/cache/triton" CUDA_CACHE_PATH="$root/cache/cuda"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export PYTHONPATH="$root/NanoJev/scripts"
python="$root/.venv/bin/python"
trainer="$root/NanoJev/scripts/train_pipeline_decisions.py"
common=(--model "$root/qwen3-0.6b" --revision c1899de289a04d12100db370d81485cdf75e47ca
        --objective gold_distribution --loss ce --precision bf16 --gradient-checkpointing
        --batch-questions 8 --microbatch-questions 1 --max-length 1024 --max-microbatch-tokens 32768
        --set-head attention --backbone-lr 2e-5 --head-lr 2e-4 --head-warmup-lr 2e-4
        --head-steps 12 --disable-native-triton --epoch-shuffle --seed 17)

train() {
    local dataset=$1 name=$2
    shift 2
    "$python" "$trainer" --input "$root/data/$dataset" --validate-only
    "$python" "$trainer" --input "$root/data/$dataset" --output-dir "$root/runs/$name" "${common[@]}" "$@"
}

case "${1:-}" in
    smoke)
        "$python" -c 'import torch; assert torch.cuda.is_available() and torch.cuda.is_bf16_supported(); print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name())'
        "$python" "$root/offline_metrics.py" tokens "$root/data/smoke/soft" "$root/qwen3-0.6b" "$root/runs/smoke_tokens.json"
        train overfit/hard overfit --steps 48 --eval-every 8 --select-by train_accuracy
        "$python" "$root/offline_metrics.py" gate "$root/runs/overfit"
        train smoke/hard smoke-hard --steps 100 --eval-every 50 --select-by dev_accuracy
        "$python" "$root/offline_metrics.py" reload "$root/runs/smoke-hard" "$root/data/smoke/hard"
        ;;
    benchmark)
        train overfit/hard benchmark-mb4 --steps 16 --eval-every 16 --select-by train_accuracy \
            --microbatch-questions 4 --max-microbatch-tokens 16384
        ;;
    paired)
        "$python" "$root/offline_metrics.py" gate "$root/runs/overfit"
        test -s "$root/runs/smoke-hard/reloaded_dev_metrics.json"
        "$python" "$root/offline_metrics.py" tokens "$root/data/main/soft" "$root/qwen3-0.6b" "$root/runs/main_tokens.json"
        formal=(--steps 1250 --eval-every 250 --select-by dev_accuracy
                --microbatch-questions "${FORMAL_MICROBATCH:-1}" --max-microbatch-tokens "${FORMAL_TOKEN_BUDGET:-32768}")
        train main/hard main-hard "${formal[@]}"
        train main/soft main-soft "${formal[@]}"
        for arm in hard soft; do
            "$python" "$root/offline_metrics.py" reload "$root/runs/main-$arm" "$root/data/main/$arm" --low "$root/data/low_test.jsonl"
        done
        "$python" "$root/offline_metrics.py" compare "$root/data/main/soft/test.jsonl" "$root/data/low_test.jsonl" "$root/runs/main-hard" "$root/runs/main-soft" "$root/runs/paired_metrics.json"
        ;;
    *) printf 'Usage: %s smoke|benchmark|paired\n' "$0" >&2; exit 2 ;;
esac
