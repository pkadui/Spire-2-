"""Evaluate the final OPD40K adapter on the same 50 seeds in both decoding modes."""

import gzip
import json
from pathlib import Path
import sys

import torch

WORK = Path(__file__).resolve().parent
BENCHMARK = WORK.parent / "a10_benchmark_50"
REASON_256 = BENCHMARK / "results_reason256_20261201" / "reason_benchmark.py"
sys.path[:0] = [str(REASON_256.parent), str(BENCHMARK)]
import run_benchmark as direct
import reason_benchmark as reason

KEY = "action_opd40k"
PARALLEL = 16
REASON_LIMIT = 256


def final_checkpoint():
    directory = WORK / "training" / "full"
    report = json.loads((directory / "summary.json").read_text(encoding="utf-8"))
    last = report["last"]
    if report["seen"] != 40000 or last["seen"] != report["seen"] or last["checkpoint"] != "adapter_40000.pt":
        raise ValueError("Expected the final adapter trained on all 40,000 decisions")
    return directory / last["checkpoint"], last["metrics"]


def direct_results(seeds, output):
    stats, records = direct.run_weight(KEY, seeds, PARALLEL, output)
    if not stats["incomplete"]:
        return stats, records
    # Preserve the first error records and rerun recoverable seeds at lower concurrency.
    failed = output / "first_attempt_errors"
    failed.mkdir(exist_ok=True)
    for record in records:
        if direct.complete(record) or record["termination"] in {"missing", "limit"}:
            continue
        saved = output / KEY / f"{record['seed']}.json"
        if saved.is_file():
            saved.replace(failed / saved.name)
    return direct.run_weight(KEY, seeds, PARALLEL // 2, output)


def reason_results(seeds, output):
    try:
        result = reason.run_weight(KEY, seeds, PARALLEL, output, True, REASON_LIMIT)
        if not result["metrics"]["incomplete"]:
            return result
    except (torch.OutOfMemoryError, TimeoutError, direct.rollout.env.EngineError,
            BrokenPipeError, EOFError) as error:
        print(json.dumps({"reason_retry": type(error).__name__, "detail": str(error)}), flush=True)
    torch.cuda.empty_cache()
    return reason.run_weight(KEY, seeds, PARALLEL // 2, output, True, REASON_LIMIT)


def main():
    dataset = direct.spec()
    seeds = dataset["seeds"]
    with gzip.open(WORK / "data/full/train.jsonl.gz", "rt", encoding="utf-8") as handle:
        train_seeds = {json.loads(line)["seed"] for line in handle}
    if train_seeds.intersection(seeds):
        raise ValueError("Training data overlap the fixed test seeds")
    checkpoint, validation = final_checkpoint()
    definition = {"name": "动作蒸馏40K（最终）", "path": str(checkpoint.relative_to(direct.ROOT)),
                  "sha256": direct.sha256(checkpoint)}
    direct.CHECKPOINTS[KEY] = definition
    reason.CHECKPOINTS[KEY] = definition
    out = WORK / "a10_test50"
    out.mkdir(exist_ok=True)
    config = {"dataset": dataset, "manifest_sha256": direct.MANIFEST_SHA, "checkpoint": definition,
              "training_examples": 40000, "modes": ["direct", "reason256"],
              "reason_token_limit": REASON_LIMIT, "parallel": PARALLEL}
    path = out / "config.json"
    if path.is_file() and json.loads(path.read_text(encoding="utf-8")) != config:
        raise ValueError("Saved evaluation was started with a different checkpoint or configuration")
    direct.save(path, config)
    (out / "direct").mkdir(exist_ok=True)
    (out / "reason256").mkdir(exist_ok=True)
    status = WORK / "logs/eval.status"
    status.write_text("direct\n", encoding="utf-8")
    print(json.dumps({"mode": "direct", "seeds": len(seeds), "checkpoint": definition}), flush=True)
    stats, records = direct_results(seeds, out / "direct")
    status.write_text("reason256\n", encoding="utf-8")
    print(json.dumps({"mode": "reason256", "seeds": len(seeds), "reason_token_limit": REASON_LIMIT}), flush=True)
    reasoning = reason_results(seeds, out / "reason256")
    report = {"config": config, "validation": validation, "direct": stats,
              "reason256": reasoning["metrics"], "reason256_vs_direct": reason.against_direct(
                  KEY, records, reasoning["runs"]
              )}
    direct.save(out / "summary.json", report)
    print(json.dumps({key: report[key] for key in ("direct", "reason256", "reason256_vs_direct")}), flush=True)
    if stats["completed"] != len(seeds) or reasoning["metrics"]["completed"] != len(seeds):
        raise RuntimeError("Some seeds did not produce verified complete runs")


if __name__ == "__main__":
    main()
