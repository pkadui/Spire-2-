"""Measure token budgets, verify checkpoint reload and compare paired policies."""

import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
import random
from types import SimpleNamespace

from prepare_defect import dump


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_lines(path):
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def spread(values):
    values = sorted(values)
    return {"min": values[0], "mean": math.fsum(values) / len(values),
            "p50": values[math.ceil(len(values) * .5) - 1],
            "p95": values[math.ceil(len(values) * .95) - 1],
            "p99": values[math.ceil(len(values) * .99) - 1], "max": values[-1]}


def tokens(args):
    from train_pipeline_decisions import load_training_examples
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True, trust_remote_code=False)
    examples, audit = load_training_examples(args.data, tokenizer, 1024)
    report = {}
    for split in sorted({row["split"] for row in audit}):
        rows = [row for row in audit if row["split"] == split]
        paths = [len(path) for example in examples if example["split"] == split for path in example["leaf_tokens"]]
        report[split] = {"n": len(rows), "candidate_count": spread(row["k"] for row in rows),
                         "single_candidate_tokens": spread(paths),
                         "decision_padded_tokens": spread(row["k"] * row["max_path_tokens"] for row in rows)}
    dump(args.output, report)
    print(json.dumps(report))


def gate(args):
    initial = read(args.run / "initial_train_metrics.json")
    summary = read(args.run / "summary.json")
    trained = summary["metrics_by_split"]["train"]
    if initial["questions"] != 32 or trained["questions"] != 32:
        raise ValueError("Overfit gate must use 32 training decisions")
    if trained["action_accuracy"] < .95 or trained["action_ce"] >= .5 * initial["action_ce"]:
        raise RuntimeError(f"Overfit gate failed: initial={initial['action_accuracy']}, trained={trained['action_accuracy']}, trained CE={trained['action_ce']}")
    print(json.dumps({"overfit_passed": True, "initial_accuracy": initial["action_accuracy"],
                      "initial_ce": initial["action_ce"], "trained_accuracy": trained["action_accuracy"],
                      "trained_ce": trained["action_ce"], "selected_step": summary["best_step"]}))


def reload_checkpoint(args):
    from predict_toy_decisions import DecisionPredictor
    from train_pipeline_decisions import evaluate_pipeline, load_training_examples

    config = read(args.run / "config.json")
    engine = DecisionPredictor(args.run, precision=config["precision"],
                               disable_native_triton=config["disable_native_triton"])
    examples, _ = load_training_examples(args.data / "dev.jsonl", engine.tokenizer, engine.limit)
    evaluation = SimpleNamespace(**config)
    dev = evaluate_pipeline(engine.model, examples, engine.tokenizer.pad_token_id, evaluation,
                            config["objective"], args.run / "reloaded_dev_predictions.jsonl")
    reference = read(args.run / "summary.json")["metrics_by_split"]["dev"]
    if dev["questions"] != reference["questions"] or dev["action_accuracy"] != reference["action_accuracy"]:
        raise RuntimeError("Reload failed to reproduce dev sample count or accuracy")
    for metric in ("action_ce", "target_ce", "target_kl"):
        if not math.isclose(dev[metric], reference[metric], rel_tol=1e-5, abs_tol=1e-5):
            raise RuntimeError(f"Reload failed to reproduce {metric}: {dev[metric]} vs {reference[metric]}")
    dump(args.run / "reloaded_dev_metrics.json", dev)
    print(json.dumps({"verified_dev_reload": str(args.run), **dev}))
    if args.low:
        examples, _ = load_training_examples(args.low, engine.tokenizer, engine.limit)
        evaluate_pipeline(engine.model, examples, engine.tokenizer.pad_token_id, evaluation,
                          config["objective"], args.run / "predictions_low.jsonl")


def kl(target, logits):
    high = max(logits)
    log_z = high + math.log(math.fsum(math.exp(z - high) for z in logits))
    return math.fsum(p * (math.log(p) - z + log_z) for p, z in zip(target, logits) if p)


def scored_rows(records, predictions):
    indexed = {p["id"]: p for p in predictions}
    if len(indexed) != len(records) or len(predictions) != len(records):
        raise ValueError("Predictions must contain exactly one entry per tested decision")
    for row in records:
        keys = list(row["questions"]["action"]["criteria"])
        action = keys.index(row["gold"]["action"])
        pred = indexed[f"{row['id']}:action"]
        if pred["candidate_ids"] != keys or pred["gold_index"] != action:
            raise ValueError(f"Mismatched test state, candidate order or action: {row['id']}")
        logits = pred["student_logits"]
        hit = int(max(range(len(keys)), key=logits.__getitem__) == action)
        target = row.get("gold_probs", {}).get("action")
        divergence = kl([target[k] for k in keys], logits) if target is not None else None
        yield (hit, divergence)


def paired_interval(seed_rows, has_kl):
    rng = random.Random(17)
    values = list(seed_rows.values())
    deltas = []
    for _ in range(2_000):
        sample = rng.choices(values, k=len(values))
        count = sum(v[0] for v in sample)
        deltas.append((sum(v[1] for v in sample) / count, sum(v[2] for v in sample) / count))

    def ci(index):
        values = sorted(row[index] for row in deltas)
        return [values[math.ceil(.025 * len(values)) - 1], values[math.ceil(.975 * len(values)) - 1]]

    return {"seed_count": len(seed_rows), "replicates": len(deltas), "accuracy_B_minus_A_CI95": ci(0),
            "kl_B_minus_A_CI95": ci(1) if has_kl else None}


def compare_split(path, prediction_paths):
    records = read_lines(path)
    pair = [list(scored_rows(records, read_lines(p))) for p in prediction_paths]
    has_kl = "gold_probs" in records[0]
    groups = defaultdict(list)
    seed_deltas = defaultdict(lambda: [0, 0, 0.0])
    for i, row in enumerate(records):
        a, b = pair[0][i], pair[1][i]
        metadata = row["metadata"]
        tally = seed_deltas[metadata["source_group_id"]]
        tally[0] += 1
        tally[1] += b[0] - a[0]
        if has_kl:
            tally[2] += b[1] - a[1]
        k = len(row["questions"]["action"]["criteria"])
        result = (a, b, int(row["gold"]["action"] == "a0"), 1.0 / k)
        groups["all"].append(result)
        groups[metadata["gold_action_kind"]].append(result)
    by_kind = {}
    for kind, values in groups.items():
        n = len(values)
        by_kind[kind] = {"n": n, "accuracy_A": sum(v[0][0] for v in values) / n,
                         "accuracy_B": sum(v[1][0] for v in values) / n,
                         "first_choice": sum(v[2] for v in values) / n,
                         "uniform_expected": math.fsum(v[3] for v in values) / n,
                         "kl_A": math.fsum(v[0][1] for v in values) / n if has_kl else None,
                         "kl_B": math.fsum(v[1][1] for v in values) / n if has_kl else None}
    return {"by_executed_action": by_kind, "paired_seed_bootstrap": paired_interval(seed_deltas, has_kl)}


def compare(args):
    roots = (args.hard, args.soft)
    logs = [read(p / "train_log.json") for p in roots]
    hashes = [[step["batch_question_ids_sha256"] for step in log] for log in logs]
    if hashes[0] != hashes[1]:
        raise ValueError("A and B did not train on the same ordered sequence of decisions")
    result = {"paired_update_count": len(hashes[0]),
              "high_coverage": compare_split(args.high, [p / "predictions_test.jsonl" for p in roots]),
              "low_coverage": compare_split(args.low, [p / "predictions_low.jsonl" for p in roots])}
    dump(args.output, result)
    print(json.dumps(result))


def pair_online_runs(runs, first, second):
    setup_keys = ("game_version", "ascension", "character", "noncombat_policy", "reference_mode",
                  "route_summary", "engine_parallel", "seed_count")
    setup = {tuple(run["summary"].get(key) for key in setup_keys) for run in runs.values()}
    if len(setup) != 1:
        raise ValueError("Online setup differs across arms")
    index = {label: {row["seed"]: row for row in run["runs"]} for label, run in runs.items()}
    seeds = set(index[first])
    if not seeds or any(set(rows) != seeds for rows in index.values()):
        raise ValueError("Online arms must use the same seeds")
    paired_rows = []
    for seed in sorted(seeds):
        pairs = {label: {key: rows[seed][key] for key in ("win", "floor", "termination")} for label, rows in index.items()}
        paired_rows.append({"seed": seed, **pairs})
    result = {"arms": {label: run["summary"] for label, run in runs.items()},
              f"only_{first}_won": sum(row[first]["win"] and not row[second]["win"] for row in paired_rows),
              f"only_{second}_won": sum(row[second]["win"] and not row[first]["win"] for row in paired_rows),
              "paired_seed_results": paired_rows}
    return result


def online(args):
    runs = {label: read(getattr(args, label)) for label in ("hard", "soft", "reference")}
    result = pair_online_runs(runs, "hard", "soft")
    dump(args.output, result)
    print(json.dumps({k: v for k, v in result.items() if k != "paired_seed_results"}))


def online_ppo(args):
    runs = {label: read(getattr(args, label)) for label in ("distilled", "ppo")}
    result = pair_online_runs(runs, "distilled", "ppo")
    dump(args.output, result)
    print(json.dumps({k: v for k, v in result.items() if k != "paired_seed_results"}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    for function, names in ((tokens, ("data", "model", "output")), (gate, ("run",)),
                            (reload_checkpoint, ("run", "data")), (compare, ("high", "low", "hard", "soft", "output")),
                            (online, ("hard", "soft", "reference", "output")), (online_ppo, ("distilled", "ppo", "output"))):
        sub = subparsers.add_parser("reload" if function is reload_checkpoint else function.__name__)
        for name in names:
            sub.add_argument(name, type=Path)
        if function is reload_checkpoint:
            sub.add_argument("--low", type=Path)
        sub.set_defaults(function=function)
    args = parser.parse_args()
    args.function(args)


if __name__ == "__main__":
    main()
