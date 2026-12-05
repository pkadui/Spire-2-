"""Select a PPO snapshot on development seeds and report a fresh paired test."""

import argparse
import json
from pathlib import Path

import numpy as np

SNAPSHOTS = ("update008", "update016", "update024")


def read_evaluation(path, prefix, count):
    data = json.loads(path.read_text(encoding="utf-8"))
    summary, runs = data["summary"], data["runs"]
    seeds = {f"{prefix}{i:04d}" for i in range(count)}
    if (len(runs) != count or summary["seed_count"] != count or {r["seed"] for r in runs} != seeds
            or summary["game_version"] != "v0.111.1" or summary["ascension"] != 10
            or not summary["student_only"] or summary["teacher_mix"] != 0
            or sum(r["win"] for r in runs) != summary["wins"]):
        raise ValueError(f"Invalid evaluation: {path}")
    return summary, {row["seed"]: row for row in runs}


def write(path, data):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--select", action="store_true")
    args = parser.parse_args()
    if args.select:
        scores = {arm: read_evaluation(Path(f"online/dev-{arm}.json"), "PPD", 64)[0]
                  for arm in ("opd", *SNAPSHOTS)}
        chosen = max(SNAPSHOTS, key=lambda arm: (scores[arm]["wins"], scores[arm]["mean_floor"]))
        write(Path("selection.json"), {"selected": chosen, "development": scores})
        print(chosen)
        return
    selection = json.loads(Path("selection.json").read_text(encoding="utf-8"))
    opd, base = read_evaluation(Path("online/test-opd.json"), "PPF", 192)
    ppo, policy = read_evaluation(Path("online/test-ppo.json"), "PPF", 192)
    expected = Path("train") / (selection["selected"] + ".pt")
    if Path(ppo["checkpoint"]).resolve() != expected.resolve():
        raise ValueError("Final evaluation used a different checkpoint")
    diff = np.array([int(policy[s]["win"]) - int(base[s]["win"]) for s in sorted(base)])
    intervals = np.random.default_rng(42987).choice(diff, (10000, len(diff)), replace=True).mean(axis=1)
    training = json.loads(Path("train/summary.json").read_text(encoding="utf-8"))
    updates = training["updates"]
    if len(updates) != 24 or sum(x["games"] for x in updates) != 768:
        raise ValueError("The planned long training budget was not completed")
    result = {"selected": selection["selected"], "updates": len(updates),
              "rollout_games": sum(x["games"] for x in updates), "decisions": sum(x["decisions"] for x in updates),
              "train_examples": sum(x["train_examples"] for x in updates), "test": {"opd": opd, "ppo": ppo},
              "paired": {"win_rate_delta": float(diff.mean()), "new_wins": int((diff == 1).sum()),
                         "lost_wins": int((diff == -1).sum()),
                         "win_rate_delta_ci95": np.quantile(intervals, (0.025, 0.975)).tolist()}}
    write(Path("report.json"), result)
    print(json.dumps(result))


if __name__ == "__main__":
    main()
