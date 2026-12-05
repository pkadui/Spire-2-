"""Rank evaluated checkpoints on the same 96 development games."""

import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--s1", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    paths = [("S1", args.baseline, args.s1)]
    paths.extend((f"stage{i}", Path(f"online/stage{i}.json"), Path(f"runs/stage{i}/best.pt"))
                 for i in range(1, 4) if Path(f"online/stage{i}.json").is_file())
    results = []
    for name, report, ckpt in paths:
        doc = json.loads(report.read_text(encoding="utf-8"))
        s = doc["summary"]
        expected = {f"QES1{i:04d}" for i in range(96)}
        if ({r["seed"] for r in doc["runs"]} != expected or len(doc["runs"]) != 96 or not s["student_only"]
                or s["game_version"] != "v0.111.1" or s["ascension"] != 10 or not ckpt.is_file()):
            raise ValueError(f"Invalid development evaluation {report}")
        results.append({"name": name, "path": str(ckpt.resolve()), "wins": s["wins"], "mean_floor": s["mean_floor"],
                        "battle_win_rate": s["battle_win_rate"]})
    best = max(results, key=lambda x: (x["wins"], x["mean_floor"]))
    if args.report:
        with args.report.open("w", encoding="utf-8") as f:
            json.dump({"selected": best, "same_development_seeds": results}, f, indent=2)
            f.write("\n")
    print(best["path"])


if __name__ == "__main__":
    main()
