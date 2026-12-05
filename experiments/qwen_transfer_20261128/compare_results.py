"""Summarize matched models and bootstrap accuracy differences by whole game seed."""

import argparse
from collections import defaultdict
import gzip
import json
from pathlib import Path
import random


def predictions(path):
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        rows = json.load(handle)
    keyed = {(row["seed"], row["index"]): row for row in rows}
    if len(keyed) != len(rows):
        raise ValueError(f"Duplicate evaluation keys in {path}")
    return keyed


def comparison(reference, other):
    if reference.keys() != other.keys():
        raise ValueError("Models were evaluated on different decisions")
    selectors = {
        "ordinary": lambda row: not row["heldout"],
        "ordinary_combat": lambda row: not row["heldout"] and row["combat"],
        "ordinary_macro": lambda row: not row["heldout"] and not row["combat"],
        "heldout": lambda row: row["heldout"],
        "heldout_option": lambda row: row["heldout_option"],
    }
    result = {}
    for name, select in selectors.items():
        by_seed = defaultdict(lambda: [0, 0, 0])
        for key, row in reference.items():
            if select(row):
                numbers = by_seed[key[0]]
                numbers[0] += 1
                numbers[1] += int(row["merged"])
                numbers[2] += int(other[key]["merged"])
        if not by_seed:
            continue
        groups = list(by_seed.values())
        n, a, b = map(sum, zip(*groups))
        rng = random.Random(391)
        draws = []
        for _ in range(2000):
            count, base, alternative = map(sum, zip(*rng.choices(groups, k=len(groups))))
            draws.append((base - alternative) / count)
        draws.sort()
        result[name] = {"n": n, "seeds": len(groups), "pretrained": a / n, "alternative": b / n,
                        "gap": (a - b) / n, "percentile_95": [draws[50], draws[1949]]}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    results = {}
    for n in (800, 2500, 10000):
        base = args.runs / f"pretrained-{n}" / "test_predictions.json.gz"
        if not base.exists():
            continue
        results[n] = {}
        reference = predictions(base)
        for arm in ("random", "small", "no-rules", "random-tuned", "compact-rules"):
            source = args.runs / f"{arm}-{n}" / "test_predictions.json.gz"
            if source.exists():
                results[n][arm] = comparison(reference, predictions(source))
    with args.output.open("x", encoding="utf-8") as handle:
        json.dump(results, handle, indent=2)
    print(f"Compared {len(results)} sample budgets")


if __name__ == "__main__":
    main()
