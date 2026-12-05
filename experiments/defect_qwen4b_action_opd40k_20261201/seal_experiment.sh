#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
exp="$PWD"
root=$(dirname -- "$exp")
name=$(basename -- "$exp")
py="$root/.venv/bin/python"
sealed="$exp/sealed_20261202"
model=defect_qwen4b_lora_20261130_20k/model
mkdir -p "$sealed" "$exp/archive_metadata"
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
export LD_LIBRARY_PATH="$root/driver${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
for stage in collect train eval; do
    test "$(cat "logs/$stage.exit")" = 0
done
test -s mode_analysis/summary.json
cd "$root"
"$py" -B -m pip freeze > "$exp/archive_metadata/python_packages.txt"
PYTHON_BIN="$py" "$py" -B - "$name" "$model" <<'PY'
import hashlib
import json
import platform
from pathlib import Path
import sys

def sha(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()

project, base = map(Path, sys.argv[1:])
validation = json.loads((project/"training/full/summary.json").read_text(encoding="utf-8"))
bench = json.loads((project/"a10_test50/summary.json").read_text(encoding="utf-8"))
data = json.loads((project/"data/full/manifest.json").read_text(encoding="utf-8"))
adapter = project/"training/full/adapter_40000.pt"
assert validation["seen"] == data["rows"] == 40000
assert bench["config"]["checkpoint"]["sha256"] == sha(adapter)
assert bench["direct"]["completed"] == bench["reason256"]["completed"] == 50
release = base.parent/"game/release_info.json"
assert json.loads(release.read_text(encoding="utf-8"))["version"] == "v0.111.1"
metadata = {
    "name": "动作40K", "base_model": "Qwen/Qwen3-4B",
    "base_revision": (base/"revision.txt").read_text(encoding="utf-8").strip(),
    "adapter": str(adapter), "adapter_sha256": bench["config"]["checkpoint"]["sha256"],
    "default_decode": "direct", "game_version": "v0.111.1", "character": "DEFECT", "ascension": 10,
    "seed_manifest_sha256": bench["config"]["manifest_sha256"],
    "training_examples": data["rows"], "training_data_sha256": data["train_sha256"],
    "validation_data_sha256": data["validation_sha256"],
    "initial_adapter_sha256": data["source_policy_sha256"], "teacher_sha256": data["teacher_sha256"],
    "python": platform.python_version(), "platform": platform.platform(),
    "base_files": {f.name: sha(f) for f in sorted(base.iterdir()) if f.is_file() and f.suffix != ".safetensors"},
    "validation": validation["last"]["metrics"],
    "test": {mode: bench[mode] for mode in ("direct", "reason256")},
}
(project/"archive_metadata/MAINLINE.json").write_text(
    json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
PY
cp -- "$model/weights.sha256" "$exp/archive_metadata/base_weight_checksums.txt"
cp -- "$(dirname -- "$model")/game/release_info.json" "$exp/archive_metadata/game_release.json"

archive="$sealed/action40k_experiment_20261202.tar.gz"
members="$sealed/experiment_members.txt"
{
    for part in collect.py collect.sh train.py run_train.sh evaluate_modes.py run_eval.sh compare_modes.py seal_experiment.sh \
                archive_metadata on_policy data training a10_test50 mode_analysis logs; do
        printf '%s\n' "$name/$part"
    done
    printf '%s\n' \
        "a10_benchmark_50/seed_manifest.json" "a10_benchmark_50/run_benchmark.py" \
        "a10_benchmark_50/results_reason256_20261201/reason_benchmark.py" \
        "defect_qwen4b_effects_20261130/train/adapter.pt" \
        "defect_qwen4b_effects_20261130/dev.jsonl.gz" \
        "teacher_audit/student_e_v165018.pt" "replay_vocab.json" \
        "qwen_transfer_20261128/card_variables.json" \
        "game-v0.111.0/engine/catalog/v0.111.0/catalog.json" \
        "game-v0.111.0/python"
    for dir in defect_qwen4b_effects_20261130 defect_qwen4b_opd_20261130 \
               defect_qwen4b_lora_20261130 defect_qwen4b_lora_20261130_20k \
               defect_distill_scale_20261129 defect_clear_20261128 defect_qwen4b_a10_retry_20261201 \
               qwen_transfer_20261128 engine_reasoning_sft_20261129 qwen_language_check_20261129; do
        find "$dir" -maxdepth 1 -type f -name '*.py' -print | sort
    done
    printf '%s\n' eval_defect_online.py
    find "$model" -maxdepth 1 -type f ! -name '*.safetensors' -print | sort
} > "$members"
echo "Writing the experiment archive."
tar --exclude='__pycache__' --exclude='*.pyc' -I 'gzip -1' -cf "$archive.tmp" -T "$members"
tar -tf "$archive.tmp" > "$sealed/archive_contents.txt"
grep -Fx "$name/training/full/adapter_40000.pt" "$sealed/archive_contents.txt"
grep -Fx "$name/a10_test50/summary.json" "$sealed/archive_contents.txt"
mv -- "$archive.tmp" "$archive"
(
    cd "$sealed"
    sha256sum "$(basename -- "$archive")" > SHA256SUMS
)
echo "Experiment archive verified."

if [ "${1:-}" = "--base" ]; then
    echo "Writing the pinned Qwen3-4B backbone archive."
    (cd "$model" && sha256sum -c weights.sha256)
    backbone="$sealed/qwen3_4b_pinned_base.tar"
    tar --dereference -cf "$backbone.tmp" "$model"
    tar -tf "$backbone.tmp" > "$sealed/base_archive_contents.txt"
    mv -- "$backbone.tmp" "$backbone"
    (
        cd "$sealed"
        sha256sum "$(basename -- "$backbone")" > BASE_SHA256SUMS
    )
    echo "Backbone archive verified."
fi
