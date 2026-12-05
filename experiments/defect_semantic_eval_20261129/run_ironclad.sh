#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
exp=$PWD
root=$(dirname -- "$exp")
py="$root/.venv/bin/python"
stage3="$root/defect_distill_scale_20261129/runs/stage3/best.pt"
control="$root/defect_opd_formal_20261129/round4/control-fit/best.pt"
opd="$root/defect_opd_formal_20261129/round4/opd-fit/best.pt"
count=48
mkdir -p logs cache tmp online
export LD_LIBRARY_PATH="$root/driver${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export XDG_CACHE_HOME="$exp/cache" TMPDIR="$exp/tmp" HF_HOME="$exp/cache/hf"
export TORCH_HOME="$exp/cache/torch" TRITON_CACHE_DIR="$exp/cache/triton" CUDA_CACHE_PATH="$exp/cache/cuda"
export DOTNET_CLI_HOME="$exp/cache/dotnet" DOTNET_CLI_TELEMETRY_OPTOUT=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1

if [ "${1:-}" = smoke ]; then
    "$py" -B evaluate_ironclad.py --check-opening
    "$py" -B evaluate_ironclad.py --checkpoint "$opd" --seeds 2 --parallel 2 --seed-prefix ICSM \
        --output smoke.json --wins-dir smoke-wins
    exit 0
fi

test -s opening.json && test -s smoke.json
if [ ! -s source.sha256 ]; then
    sha256sum "$stage3" "$control" "$opd" > source.sha256
fi
sha256sum -c source.sha256
for arm in opd stage3 control; do
    checkpoint=${!arm}
    if [ ! -s "online/$arm.json" ]; then
        "$py" -B evaluate_ironclad.py --checkpoint "$checkpoint" --seeds "$count" --parallel 12 \
            --seed-prefix ICZ --output "online/$arm.json" --wins-dir "online/$arm-wins" > "logs/$arm.log" 2>&1
    fi
    shopt -s nullglob
    wins=("online/$arm-wins/"*.json)
    if (( ${#wins[@]} > 0 )) && [ ! -s "online/$arm-verified.json" ]; then
        "$py" -B evaluate_ironclad.py --replay "${wins[0]}" --output "online/$arm-verified.json" \
            > "logs/$arm-replay.log" 2>&1
    fi
done
if [ ! -s report.json ]; then "$py" -B evaluate_ironclad.py --summarize "$count"; fi
sha256sum -c source.sha256 > logs/source-check.log
tar -czf ironclad_zero_shot.tar.gz report.json opening.json smoke.json source.sha256 logs/source-check.log online
sha256sum ironclad_zero_shot.tar.gz > ironclad_zero_shot.sha256
