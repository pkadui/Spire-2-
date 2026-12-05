#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
exp=$PWD
root=$(dirname -- "$exp")
mkdir -p logs cache tmp
export LD_LIBRARY_PATH="$root/driver${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export XDG_CACHE_HOME="$exp/cache" TMPDIR="$exp/tmp" HF_HOME="$exp/cache/hf"
export TORCH_HOME="$exp/cache/torch" TRITON_CACHE_DIR="$exp/cache/triton" CUDA_CACHE_PATH="$exp/cache/cuda"
export DOTNET_CLI_HOME="$exp/cache/dotnet" DOTNET_CLI_TELEMETRY_OPTOUT=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1

sha256sum "$root/teacher_audit/student_e_v165018.pt" \
    "$root/defect_distill_scale_20261129/runs/stage3/best.pt" > source.sha256
"$root/.venv/bin/python" -B collect_opd.py --output pilot
sha256sum -c source.sha256
tar -czf opd_pilot_results.tar.gz pilot/report.json pilot/disagreements.json pilot/pilot.jsonl.gz source.sha256
sha256sum opd_pilot_results.tar.gz > opd_pilot_results.sha256
