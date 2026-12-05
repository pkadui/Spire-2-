"""Verify paired test runs and summarize the formal OPD comparison."""

import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "defect_role_ablation_20261129"))
from evaluate_roles import compare, metrics, write_json


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def main():
    rounds = []
    training_seeds = set()
    base = ROOT / "defect_distill_scale_20261129/runs/stage3/best.pt"
    checkpoints = {"stage3": base, "opd": base, "control": base}
    for i in range(1, 5):
        work = Path(f"round{i}")
        student = read(work / "student-rollouts/report.json")
        control = read(work / "control-data/report.json")
        seeds = sorted(run["seed"] for run in student["runs"])
        if (seeds != control["same_rollout_seeds"] or set(seeds) & training_seeds
                or student["sampled"] != 25000 or control["sampled"] != 25000
                or student["sampled_coverage"] != control["sampled_coverage"]):
            raise ValueError(f"Unmatched or overlapping data in round {i}")
        training_seeds.update(seeds)
        fit = {arm: read(work / f"{arm}-fit/summary.json") for arm in ("opd", "control")}
        if Path(student["student"]).resolve() != checkpoints["opd"].resolve():
            raise ValueError(f"Round {i} was collected from the wrong student")
        if any(doc["samples"] != 25000 or len(doc["history"]) != 1
               or Path(doc["initial_checkpoint"]).resolve() != checkpoints[arm].resolve()
               for arm, doc in fit.items()):
            raise ValueError(f"Training budget did not match in round {i}")
        for arm in fit:
            checkpoints[arm] = work / f"{arm}-fit/best.pt"
        rounds.append({"round": i, "training_seeds": len(seeds), "coverage": student["sampled_coverage"],
                       "student_state_agreement": student["metrics"]["all"],
                       "offline_test": {arm: doc["test"] for arm, doc in fit.items()}})

    records = {}
    seeds = [f"OPF{i:04d}" for i in range(192)]
    for arm in ("stage3", "control", "opd"):
        doc = read(f"online/{arm}.json")
        s = doc["summary"]
        if (sorted(row["seed"] for row in doc["runs"]) != seeds or set(seeds) & training_seeds
                or not s["student_only"] or s["game_version"] != "v0.111.1" or s["ascension"] != 10
                or Path(s["checkpoint"]).resolve() != checkpoints[arm].resolve()):
            raise ValueError(f"Invalid frozen evaluation for {arm}")
        records[arm] = doc["runs"]
    result = {"game_version": "v0.111.1", "ascension": 10, "rounds": rounds,
              "arms": {arm: metrics(rows) for arm, rows in records.items()},
              "paired": {"opd_vs_stage3": compare(records["stage3"], records["opd"]),
                         "control_vs_stage3": compare(records["stage3"], records["control"]),
                         "opd_vs_control": compare(records["control"], records["opd"])}}
    write_json(Path("report.json"), result)
    print(json.dumps(result, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
