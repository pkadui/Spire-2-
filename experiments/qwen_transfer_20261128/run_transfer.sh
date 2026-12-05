#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
exp=$PWD
root=$(dirname -- "$exp")
python="$root/.venv/bin/python"
mkdir -p cache tmp logs runs
export LD_LIBRARY_PATH="$root/driver${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export XDG_CACHE_HOME="$exp/cache" TMPDIR="$exp/tmp" HF_HOME="$exp/cache/hf"
export TORCH_HOME="$exp/cache/torch" TRITON_CACHE_DIR="$exp/cache/triton" CUDA_CACHE_PATH="$exp/cache/cuda"
export DOTNET_CLI_HOME="$exp/cache/dotnet" DOTNET_CLI_TELEMETRY_OPTOUT=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1

fit() {
    local arm=$1 samples=$2 epochs=$3 kind=$4 lr=$5
    shift 5
    local name="$arm-$samples"
    if [ -s "runs/$name/summary.json" ]; then
        return
    fi
    "$python" -B transfer_policy.py --model "$root/qwen3-0.6b" --data dataset --output "runs/$name" \
        --kind "$kind" --samples "$samples" --epochs "$epochs" --lr "$lr" "$@" 2>&1 | tee "logs/$name.log"
}

case "${1:-}" in
    prepare)
        test -s teacher.json
        "$python" -B data_transfer.py --traces traces --localization game/res/localization/eng \
            --output dataset --train 10000 --eval-per-group 400
        ;;
    compare)
        test -s dataset/data_manifest.json
        for n in "${@:2}"; do
            fit pretrained "$n" 2 pretrained 0.00002
            fit random "$n" 2 random 0.00002
            fit small "$n" 2 small 0.0003
            fit no-rules "$n" 2 pretrained 0.00002 --no-rules
        done
        ;;
    play)
        mkdir -p online
        if [ ! -s online/teacher.json ]; then
            "$python" -B "$root/eval_defect_online.py" --game-version v0.111.1 --game-dir "$exp/game" \
                --reference "$root/teacher_audit/student_e_v165018.pt" --seed-prefix QO --seeds 24 --parallel 8 \
                --output online/teacher.json > logs/play-teacher.log 2>&1
        fi
        for run in "${@:2}"; do
            if [ -s "online/$run.json" ]; then
                continue
            fi
            "$python" -B play_transfer.py --checkpoint "runs/$run/best.pt" --output "online/$run.json" \
                2>&1 | tee "logs/play-$run.log"
        done
        ;;
    *)
        printf 'Usage: bash run_transfer.sh prepare | compare 800 2500 10000 | play RUN...\n' >&2
        exit 2
        ;;
esac
