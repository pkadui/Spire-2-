"""Prepare disjoint, stratified teacher batches for continued S1 distillation."""

import argparse
from collections import Counter
from pathlib import Path
import json
import random
import shutil
import sys

ROOT = Path(__file__).resolve().parents[1]
S1 = ROOT / "defect_clear_20261128"
sys.path[:0] = [str(S1), str(ROOT / "qwen_transfer_20261128")]
from data_transfer import write_rows
from prepare_clear import examples
from transfer_policy import load_rows


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--traces", type=Path, required=True)
    ap.add_argument("--game", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--new-per-stage", type=int, default=100000)
    ap.add_argument("--stages", type=int, default=3)
    ap.add_argument("--rehearsal", type=int, default=5000)
    args = ap.parse_args()
    if args.output.exists() or min(args.new_per_stage, args.stages) < 1 or args.rehearsal < 0:
        ap.error("Use a fresh directory and positive budgets")
    report = json.loads((args.traces / "summary.json").read_text(encoding="utf-8"))
    seeds = [r["seed"] for r in report["runs"] if r["termination"] == "done"]
    if len(seeds) < 12 or len(seeds) != len(set(seeds)):
        raise ValueError("Insufficient distinct completed teacher runs")
    loc = args.game / "res/localization/eng"
    rng = random.Random(1337)
    macro, combat = [], []
    for row in examples(args.traces, seeds, loc, 0.25):
        (combat if row["combat"] else macro).append(row)
    rng.shuffle(macro)
    rng.shuffle(combat)
    n_each = min(args.new_per_stage, (len(macro) + len(combat)) // args.stages)
    if n_each < min(40000, args.new_per_stage):
        raise RuntimeError("The completed corpus did not supply enough decisions for the planned stages")
    n_macro = min(round(0.18 * n_each), len(macro) // args.stages)
    n_combat = min(n_each - n_macro, len(combat) // args.stages)
    n_macro = min(n_each - n_combat, len(macro) // args.stages)
    prior = load_rows(S1 / "data-S1/train.jsonl.gz")
    rng.shuffle(prior)
    if len(prior) < args.rehearsal * args.stages:
        raise ValueError("Insufficient old training decisions for the requested rehearsal")
    args.output.mkdir()
    manifest = {"teacher_completed": len(seeds), "available_new_combat": len(combat),
                "available_new_macro": len(macro), "batches": {}}
    for i in range(args.stages):
        new = combat[i*n_combat:(i+1)*n_combat] + macro[i*n_macro:(i+1)*n_macro]
        old = prior[i*args.rehearsal:(i+1)*args.rehearsal]
        train = new + old
        rng.shuffle(train)
        out = args.output / f"stage{i+1}"
        out.mkdir()
        write_rows(out / "train.jsonl.gz", train)
        for split in ("dev", "test"):
            shutil.copyfile(S1 / "data-S1" / (split + ".jsonl.gz"), out / (split + ".jsonl.gz"))
        manifest["batches"][f"stage{i+1}"] = {"new_decisions": len(new), "rehearsal": len(old),
                                             "total": len(train), "new_seeds": len({r["seed"] for r in new}),
                                             "phases": dict(Counter("combat" if r["combat"] else "macro" for r in train))}
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest), flush=True)


if __name__ == "__main__":
    main()
