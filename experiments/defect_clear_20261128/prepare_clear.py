"""Build full-game distillation data, including teacher labels on student rollouts."""

import argparse
from collections import Counter
import json
from pathlib import Path
import random
import sys

ROOT = Path(__file__).resolve().parents[1]
TRANSFER = ROOT / "qwen_transfer_20261128"
sys.path.insert(0, str(TRANSFER))
from data_transfer import Renderer, load_run, write_rows


def examples(directory, names, localization, hard_mix):
    vocab = json.loads((directory / "vocab.json").read_text(encoding="utf-8"))
    renderer = Renderer(vocab, localization)
    for name in sorted(names):
        for row in load_run(directory / (name + ".jsonl.gz"), renderer):
            row["heldout"] = row["heldout_option"] = False
            row["rules"] = []
            if hard_mix:
                row["p"] = [p * (1.0 - hard_mix) for p in row["p"]]
                row["p"][row["gold"]] += hard_mix
            yield row


def seed_names(directory):
    return [path.name.split(".")[0] for path in directory.glob("*.jsonl.gz")]


def stratified(rows, limit, macro_share, rng):
    combat = [row for row in rows if row["combat"]]
    macro = [row for row in rows if not row["combat"]]
    rng.shuffle(combat)
    rng.shuffle(macro)
    n_macro = min(len(macro), round(limit * macro_share))
    n_combat = min(len(combat), limit - n_macro)
    # Extra domain rows fill a budget only when the other domain is exhausted.
    n_macro = min(len(macro), limit - n_combat)
    selected = combat[:n_combat] + macro[:n_macro]
    rng.shuffle(selected)
    return selected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--game", type=Path, required=True)
    parser.add_argument("--teacher-budget", type=int, default=38000)
    parser.add_argument("--rollout-budget", type=int, default=16000)
    parser.add_argument("--rollouts", type=Path, nargs="*", default=[])
    args = parser.parse_args()
    if args.output.exists() or min(args.teacher_budget, args.rollout_budget) < 1:
        parser.error("Use positive budgets and a fresh output directory")
    loc = args.game / "res/localization/eng"
    template = json.loads((TRANSFER / "dataset/data_manifest.json").read_text(encoding="utf-8"))["splits"]
    rng = random.Random(2197)
    old_traces = ROOT / "teacher_audit/full_run_traces"
    train_teacher = list(examples(TRANSFER / "traces", template["train"]["seeds"], loc, 0.25))
    train_teacher.extend(examples(old_traces, seed_names(old_traces), loc, 0.25))
    teacher = stratified(train_teacher, args.teacher_budget, 0.22, rng)
    del train_teacher
    aggregate = []
    seen = {row["seed"] for row in teacher} | set(template["dev"]["seeds"] + template["test"]["seeds"])
    for location in args.rollouts:
        names = seed_names(location)
        if set(names) & seen:
            raise ValueError(f"Seed overlap in {location}")
        seen.update(names)
        aggregate.extend(examples(location, names, loc, 0.25))
    on_policy = stratified(aggregate, args.rollout_budget, 0.22, rng)
    train = teacher + on_policy
    rng.shuffle(train)
    args.output.mkdir()
    summary = {"teacher_rows": len(teacher), "student_rollout_rows": len(on_policy), "hard_mix": 0.25}
    splits = {"train": train}
    for name in ("dev", "test"):
        pool = list(examples(TRANSFER / "traces", template[name]["seeds"], loc, 0.0))
        splits[name] = stratified(pool, 1200, 0.5, rng)
    for name, rows in splits.items():
        write_rows(args.output / (name + ".jsonl.gz"), rows)
        summary[name] = {"rows": len(rows), "choices": dict(Counter("combat" if row["combat"] else "macro" for row in rows)),
                         "seeds": sorted({row["seed"] for row in rows})}
    (args.output / "manifest.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
