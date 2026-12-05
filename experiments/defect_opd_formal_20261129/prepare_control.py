"""Collect greedy teacher trajectories on the same seeds and match OPD strata."""

import argparse
from collections import Counter, defaultdict
import gzip
import json
from pathlib import Path
import sys

from collect_opd import QUOTAS, WORK, Renderer, bucket, coverage, load_run, select_keys, write_json, write_rows
import collect_teacher


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--student-rollouts", type=Path, required=True)
    parser.add_argument("--teacher-rollouts", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed-prefix", required=True)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    student = json.loads((args.student_rollouts / "report.json").read_text(encoding="utf-8"))
    seeds = sorted(run["seed"] for run in student["runs"])
    if seeds != [f"{args.seed_prefix}{i:05d}" for i in range(len(seeds))]:
        raise ValueError("Student trajectory seeds do not match the planned experiment series")
    if args.output.exists():
        raise FileExistsError(args.output)
    trace_dir = args.teacher_rollouts
    if not (trace_dir / "summary.json").is_file():
        original = collect_teacher.new_run

        def greedy_run(index, prefix):
            return {**original(index, prefix), "stochastic": False}

        collect_teacher.WORK = WORK
        collect_teacher.new_run = greedy_run
        sys.argv = [sys.argv[0], "--seeds", str(len(seeds)), "--parallel", "20",
                    "--seed-prefix", args.seed_prefix, "--output", str(trace_dir), "--check-cpu"]
        collect_teacher.main()

    teacher = json.loads((trace_dir / "summary.json").read_text(encoding="utf-8"))
    if (sorted(run["seed"] for run in teacher["runs"]) != seeds
            or any(run["stochastic"] for run in teacher["runs"])):
        raise ValueError("Control trajectories must use the same seeds and greedy teacher actions")
    vocab = json.loads((trace_dir / "vocab.json").read_text(encoding="utf-8"))
    renderer = Renderer(vocab, WORK / "game/res/localization/eng")
    strata = defaultdict(list)
    rows = {}
    for run in teacher["runs"]:
        if run["termination"] != "done":
            continue
        path = trace_dir / (run["seed"] + ".jsonl.gz")
        with gzip.open(path, "rt", encoding="utf-8") as handle:
            next(handle)
            buckets = [bucket(row) for row in map(json.loads, handle)]
        for row in load_run(path, renderer):
            key = (row["seed"], row["index"])
            strata[buckets[row["index"]]].append(key)
            rows[key] = {**row, "rules": [], "heldout": False, "heldout_option": False}
    selected = select_keys(strata, student["sampled"], None if args.smoke else QUOTAS, 82211)
    counts = coverage({group: sum(key in selected for key in keys) for group, keys in strata.items()})
    if not args.smoke and counts != student["sampled_coverage"]:
        raise ValueError("OPD and control differ in the number of decisions by coverage stratum")
    args.output.mkdir()
    dataset = [rows[key] for key in sorted(selected)]
    write_rows(args.output / "train.jsonl.gz", dataset)
    write_json(args.output / "report.json", {"sampled": len(dataset), "same_rollout_seeds": seeds,
                                             "terminations": Counter(run["termination"] for run in teacher["runs"]),
                                             "raw_coverage": coverage({k: len(v) for k, v in strata.items()}),
                                             "sampled_coverage": counts})


if __name__ == "__main__":
    main()
