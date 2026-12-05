#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
exp=$PWD
root=$(dirname -- "$exp")
py="$root/.venv/bin/python"
mkdir -p logs cache tmp
export LD_LIBRARY_PATH="$root/driver${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export XDG_CACHE_HOME="$exp/cache" TMPDIR="$exp/tmp" HF_HOME="$exp/cache/hf"
export TORCH_HOME="$exp/cache/torch" TRITON_CACHE_DIR="$exp/cache/triton" CUDA_CACHE_PATH="$exp/cache/cuda"
export DOTNET_CLI_HOME="$exp/cache/dotnet" DOTNET_CLI_TELEMETRY_OPTOUT=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1

if [ "${1:-}" = smoke ]; then
    "$py" -B evaluate_roles.py --smoke --output smoke
    exit 0
fi

test -s smoke/report.json
baseline="$root/defect_distill_scale_20261129/online/independent.json"
if [ ! -s source.sha256 ]; then
    sha256sum "$root/teacher_audit/student_e_v165018.pt" \
        "$root/defect_distill_scale_20261129/runs/stage3/best.pt" "$baseline" > source.sha256
fi
sha256sum -c source.sha256
if [ ! -s full/report.json ]; then
    "$py" -B evaluate_roles.py --output full
fi
sha256sum -c source.sha256
cp "$baseline" full/B_reused.json
tar -czf role_ablation_results.tar.gz full/report.json full/completed.jsonl full/B_reused.json source.sha256
sha256sum role_ablation_results.tar.gz > role_ablation_results.sha256
