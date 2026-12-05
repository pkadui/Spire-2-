"""Compare the two saved A10 policies and rescore the same logged states."""

import argparse
from collections import Counter, defaultdict
import gzip
import json
from pathlib import Path
import random
import statistics
import sys

WORK = Path(__file__).resolve().parent
BENCH = WORK / "a10_test50"
KEY = "action_opd40k"
DRAWS_PER_SEED_AND_PHASE = 6


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def save(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def rows(path):
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        return list(map(json.loads, handle))


def decision_type(row):
    return row["prompt"].splitlines()[0]


def move_mentioned(row):
    text = row["reason_used"].removeprefix("Reason:").strip().casefold()
    # Match only an exact candidate, with the same named target and slot where present.
    matches = {move for move in row["legal"].values()
               if text == move.casefold() or any(text.startswith(move.casefold()+p) for p in (":", "."))}
    return next(iter(matches)) if len(matches) == 1 else None


def describe(verified):
    floors = [r["floor"] for r in verified]
    return {"n": len(floors), "mean_floor": statistics.mean(floors), "max_floor": max(floors),
            "median_floor": statistics.median(floors), "wins": sum(r["win"] for r in verified),
            "reached": {str(k): sum(f >= k for f in floors) for k in (17, 18, 25, 33, 34, 40, 45, 48, 49)}}


def analyze():
    config = read(BENCH / "config.json")
    seeds = config["dataset"]["seeds"]
    directories = {mode: BENCH / mode / KEY for mode in ("direct", "reason256")}
    direct, reasoning, aligned, sample = [], [], [], []
    first_changes = []
    all_tokens = []
    caps = 0
    mentions = Counter()
    samples_to_review = []
    rng = random.Random(87831)
    for seed in seeds:
        base, assisted = [read(directories[mode]/f"{seed}.json") for mode in directories]
        assert all(x["termination"] == "done" and x["replay_verified"] for x in (base, assisted))
        direct.append(base)
        reasoning.append(assisted)
        head, *trace = rows(directories["reason256"]/f"{seed}.jsonl.gz")
        assert head == assisted
        assert [r["action"] for r in trace] == assisted["actions"]
        step = next((i for i, (a, b) in enumerate(zip(base["actions"], assisted["actions"])) if a != b), None)
        pair = {"seed": seed, "direct_floor": base["floor"], "reason_floor": assisted["floor"],
                "direct_win": base["win"], "reason_win": assisted["win"], "delta": base["floor"]-assisted["floor"]}
        if step is not None:
            row = trace[step]
            move_list = list(row["legal"].values())
            assert move_list[row["action"]] == row["move"]
            pair.update(step=step, floor_at_split=row["floor"], phase=decision_type(row),
                        direct_move=move_list[base["actions"][step]], reason_move=row["move"],
                        same_rendered_move=move_list[base["actions"][step]] == row["move"],
                        reason_capped=row["hit_token_limit"])
            first_changes.append({**pair, "reason": row["reason_used"], "prompt": row["prompt"],
                                  "direct_index": base["actions"][step], "reason_index": assisted["actions"][step]})
        else:
            assert base["actions"] == assisted["actions"]
        aligned.append(pair)
        stages = defaultdict(list)
        for r in trace:
            if "reason_used" not in r:
                continue
            all_tokens.append(r["generated_tokens"])
            caps += r["hit_token_limit"]
            move = move_mentioned(r)
            if move:
                mentions["exact_opening_candidate"] += 1
                if move != r["move"]:
                    mentions["opening_candidate_other_than_executed"] += 1
                    if len(samples_to_review) < 30 and r["floor"] > 15:
                        samples_to_review.append({**r, "seed": seed, "opening_candidate": move})
            phase = "combat" if "\nHand: " in r["prompt"] else "macro"
            stages[phase].append({**r, "seed": seed, "phase": phase})
        for phase in ("combat", "macro"):
            group = stages[phase]
            sample.extend(rng.sample(group, min(len(group), DRAWS_PER_SEED_AND_PHASE)))
    report = {"direct": describe(direct), "reason256": describe(reasoning),
              "paired": read(BENCH/"summary.json")["reason256_vs_direct"],
              "first_split": {"n": len(first_changes), "step_zero": sum(r["step"] == 0 for r in first_changes),
                              "same_rendered_move": sum(r["same_rendered_move"] for r in first_changes),
                              "caps": sum(r["reason_capped"] for r in first_changes),
                              "floor": dict(Counter(r["floor_at_split"] for r in first_changes)),
                              "phase": dict(Counter(r["phase"] for r in first_changes))},
              "reason_size": {"generated": len(all_tokens), "caps": caps, "median": statistics.median(all_tokens),
                              "p95": sorted(all_tokens)[(len(all_tokens)*95-1)//100],
                              "mean": statistics.mean(all_tokens), **mentions}}
    return report, aligned, first_changes, sample, samples_to_review


def score_inputs(model, tokenizer, tokens, ids, legal):
    import torch
    inputs = tokenizer.pad({"input_ids": ids}, padding=True, return_tensors="pt").to("cuda")
    with torch.inference_mode():
        hidden = model.model(**inputs, use_cache=False).last_hidden_state[:, -1]
        scores = model.get_output_embeddings()(hidden)
        return [int(logits[[tokens[label] for label in options]].argmax()) for logits, options in zip(
            scores, legal, strict=True
        )]


def rescore(sample):
    import torch

    path = WORK.parent / "a10_benchmark_50"
    sys.path.insert(0, str(path))
    from run_benchmark import rollout, sha256

    definition = read(BENCH/"config.json")["checkpoint"]
    checkpoint = WORK.parent / definition["path"]
    if sha256(checkpoint) != definition["sha256"]:
        raise ValueError("Checkpoint differs from the evaluated adapter")
    tokenizer, model = rollout.load_policy(checkpoint)
    tokens = rollout.label_tokens(tokenizer, rollout.action_labels(tokenizer))
    encode = lambda text: tokenizer.encode(text, add_special_tokens=False)
    direct_suffix, reason_suffix = encode("Action:"), encode("\nAction:")
    results = []
    for offset in range(0, len(sample), 8):
        batch = sample[offset:offset+8]
        contexts = [encode(rollout.chat(tokenizer, row["prompt"])) for row in batch]
        labels = [list(row["legal"]) for row in batch]
        base_ids = [ctx + direct_suffix for ctx in contexts]
        reason_ids = [ctx + encode(row["reason_used"]) + reason_suffix
                      for ctx, row in zip(contexts, batch, strict=True)]
        direct = score_inputs(model, tokenizer, tokens, base_ids, labels)
        assisted = score_inputs(model, tokenizer, tokens, reason_ids, labels)
        for row, d, r in zip(batch, direct, assisted, strict=True):
            moves = list(row["legal"].values())
            results.append({"seed": row["seed"], "step": row["step"], "floor": row["floor"], "hp": row["hp"],
                            "phase": row["phase"], "decision_type": decision_type(row), "generated_tokens": row["generated_tokens"],
                            "capped": row["hit_token_limit"], "logged_index": row["action"],
                            "direct_index": d, "reason_index": r, "direct_move": moves[d], "reason_move": moves[r],
                            "reason": row["reason_used"], "prompt": row["prompt"]})
    torch.cuda.empty_cache()
    return results


def summarize_rescore(results):
    stats = {}
    for phase in ("all", "combat", "macro"):
        rows = [r for r in results if phase == "all" or r["phase"] == phase]
        flips = [r for r in rows if r["direct_index"] != r["reason_index"]]
        changed = [r for r in flips if r["direct_move"] != r["reason_move"]]
        stats[phase] = {"n": len(rows), "replicates_logged_reason": sum(r["reason_index"] == r["logged_index"] for r in rows),
                        "index_flips": len(flips), "different_rendered_moves": len(changed),
                        "different_moves_no_cap": sum(not r["capped"] for r in changed),
                        "capped": sum(r["capped"] for r in rows),
                        "direct_end_reason_other": sum(r["direct_move"] == "end turn" for r in changed),
                        "reason_end_direct_other": sum(r["reason_move"] == "end turn" for r in changed)}
    return stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rescore", action="store_true")
    args = parser.parse_args()
    report, aligned, changes, sample, review = analyze()
    out = WORK / "mode_analysis"
    out.mkdir(exist_ok=True)
    for name, value in (("paired_runs", aligned), ("first_divergences", changes), ("rationale_review", review)):
        save(out/f"{name}.json", value)
    if args.rescore:
        results = rescore(sample)
        save(out/"same_state_rescore.json", results)
        report["rescore"] = summarize_rescore(results)
    save(out/"summary.json", report)
    print(json.dumps(report, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
