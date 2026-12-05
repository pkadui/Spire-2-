#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
exp=$PWD
root=$(dirname -- "$exp")
py="$root/.venv/bin/python"
stage3="$root/defect_distill_scale_20261129/runs/stage3/best.pt"
fit="$root/defect_clear_20261128/fit_clear.py"
validation="$root/defect_clear_20261128/data-S1"
mkdir -p logs cache tmp online
export LD_LIBRARY_PATH="$root/driver${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export XDG_CACHE_HOME="$exp/cache" TMPDIR="$exp/tmp" HF_HOME="$exp/cache/hf"
export TORCH_HOME="$exp/cache/torch" TRITON_CACHE_DIR="$exp/cache/triton" CUDA_CACHE_PATH="$exp/cache/cuda"
export DOTNET_CLI_HOME="$exp/cache/dotnet" DOTNET_CLI_TELEMETRY_OPTOUT=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1

if [ "${1:-}" = smoke ]; then
    mkdir smoke
    "$py" -B collect_opd.py --student "$stage3" --seed-prefix OPDSM --max-seeds 2 --parallel 2 \
        --target 200 --smoke --output smoke/student-rollouts
    "$py" -B prepare_control.py --seed-prefix OPDSM --student-rollouts smoke/student-rollouts \
        --teacher-rollouts smoke/teacher-rollouts --output smoke/control-data --smoke
    exit 0
fi

test -s smoke/control-data/report.json
if [ ! -s source.sha256 ]; then
    sha256sum "$stage3" "$root/teacher_audit/student_e_v165018.pt" "$root/qwen3-0.6b/model.safetensors" \
        "$validation/dev.jsonl.gz" "$validation/test.jsonl.gz" > source.sha256
fi
sha256sum -c source.sha256
opd="$stage3"
control="$stage3"
for i in 1 2 3 4; do
    round_dir="round$i"
    mkdir -p "$round_dir"
    if [ ! -s "$round_dir/student-rollouts/report.json" ]; then
        "$py" -B collect_opd.py --student "$opd" --seed-prefix "OPD$i" --output "$round_dir/student-rollouts" \
            > "logs/$round_dir-opd-collect.log" 2>&1
    fi
    if [ ! -s "$round_dir/control-data/report.json" ]; then
        "$py" -B prepare_control.py --seed-prefix "OPD$i" --student-rollouts "$round_dir/student-rollouts" \
            --teacher-rollouts "$round_dir/teacher-rollouts" --output "$round_dir/control-data" \
            > "logs/$round_dir-control-collect.log" 2>&1
    fi
    mkdir -p "$round_dir/opd-data"
    cp "$round_dir/student-rollouts/pilot.jsonl.gz" "$round_dir/opd-data/train.jsonl.gz"
    for arm in opd control; do
        in="$opd"
        if [ "$arm" = control ]; then in="$control"; fi
        data="$round_dir/$arm-data"
        cp "$validation/dev.jsonl.gz" "$validation/test.jsonl.gz" "$data/"
        if [ ! -s "$round_dir/$arm-fit/summary.json" ]; then
            "$py" -B "$fit" --init "$in" --data "$data" --output "$round_dir/$arm-fit" \
                --lr 8e-6 --head-lr 8e-5 --validate-every 2000 > "logs/$round_dir-$arm-train.log" 2>&1
        fi
    done
    opd="$exp/$round_dir/opd-fit/best.pt"
    control="$exp/$round_dir/control-fit/best.pt"
done
for arm in stage3 control opd; do
    checkpoint="$opd"
    if [ "$arm" = stage3 ]; then checkpoint="$stage3"; fi
    if [ "$arm" = control ]; then checkpoint="$control"; fi
    if [ ! -s "online/$arm.json" ]; then
        "$py" -B evaluate_formal.py --checkpoint "$checkpoint" --output "online/$arm.json" \
            --seed-prefix OPF --seeds 192 --parallel 12 --wins-dir "online/$arm-wins" > "logs/$arm-eval.log" 2>&1
    fi
done
if [ ! -s report.json ]; then "$py" -B report_formal.py; fi
sha256sum -c source.sha256 > logs/source-check.log
tar -czf opd_formal_results.tar.gz report.json source.sha256 logs/source-check.log online \
    round*/student-rollouts/report.json round*/control-data/report.json round*/*-fit/summary.json
sha256sum opd_formal_results.tar.gz > opd_formal_results.sha256
