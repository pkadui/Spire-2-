"""Repack verified game decisions for the Qwen3 native Thinking chat template."""

from collections import Counter
from contextlib import ExitStack
import gzip
import hashlib
import json
from pathlib import Path
import re
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "defect_qwen4b_loss_parts_20261201"))
from prepare_semantic import clean_prompt

SOURCES = {
    "effects49k": ROOT / "defect_qwen4b_effects_20261130",
    "tactical14k": ROOT / "defect_qwen4b_tactical_reason_20261201" / "data",
}
MODEL = ROOT / "defect_qwen4b_lora_20261130_20k" / "model"
MODEL_NAME = "Qwen/Qwen3-4B"
EXPECTED_REVISION = "1cfa9a7208912126459214e8b04321603b3df60c"
LEGAL = "\n\nLegal moves:\n"
SYSTEM = (
    "Play Slay the Spire 2 as the Defect at Ascension 10 and try to clear the run. "
    "Use the visible state, listed effects and legal moves. When reasoning, identify the main constraint, "
    "compare relevant options, and consider their payoff for the rest of the turn or the deck. "
    "Treat unknown draws and random outcomes as conditional. "
    "Give exactly one legal label in the final answer, in the form Action: LABEL."
)
RESOURCES = re.compile(r"^HP \d+/\d+; block \d+; energy \d+/\d+", re.M)
MACRO_RESOURCES = re.compile(r"\bHP \d+/\d+, gold \d+")
FORECAST = re.compile(r"^End turn forecast: [^\n]+", re.M)
LABEL = re.compile(r"[A-Z]{1,2}")
CONTROL = re.compile(r"<think>|</think>|<\|(?:im_start|im_end|endoftext)\|>")


def read_rows(path):
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        yield from map(json.loads, handle)


def digest(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def legal_moves(row):
    _, separator, tail = row["prompt"].rpartition(LEGAL)
    pairs = [line.split(": ", 1) for line in tail.splitlines() if line.strip()]
    if not separator or not pairs or any(len(p) != 2 or not LABEL.fullmatch(p[0]) for p in pairs):
        raise ValueError(f"Invalid legal moves for {row['id']}")
    moves = dict(pairs)
    if len(moves) != len(pairs) or row["gold"] not in moves or row["gold"] not in row["equivalent"]:
        raise ValueError(f"Invalid choice labels for {row['id']}")
    if not set(row["equivalent"]) <= set(moves):
        raise ValueError(f"Invalid equivalent choice labels for {row['id']}")
    return moves


def move_key(text):
    return " ".join(text.split(" | Outcome: ", 1)[0].split())


def compare_sources(effect, tactical, audit):
    if effect["seed"] != tactical["seed"] or effect["phase"] != tactical["phase"]:
        raise ValueError(f"Incompatible phases or seeds for {effect['id']}")
    left, right = legal_moves(effect), legal_moves(tactical)
    if Counter(map(move_key, left.values())) != Counter(map(move_key, right.values())):
        audit["differing_candidate_sets"] += 1
    left_choice, right_choice = move_key(left[effect["gold"]]), move_key(right[tactical["gold"]])
    if left_choice == right_choice:
        return None
    audit["differing_gold_moves"] += 1
    left_eq = {move_key(left[label]) for label in effect["equivalent"]}
    right_eq = {move_key(right[label]) for label in tactical["equivalent"]}
    if left_eq & right_eq:
        return None
    audit["disjoint_gold_equivalents"] += 1
    return {"id": effect["id"], "effects49k": left_choice, "tactical14k": right_choice}


def effect_analysis(row, prompt, moves):
    reason = (row.get("reason") or "").strip()
    if not reason:
        return "", "action_only"
    state = prompt.rpartition(LEGAL)[0]
    facts = RESOURCES.search(state) if row["phase"] == "combat" else MACRO_RESOURCES.search(state)
    lines = []
    if facts:
        situation = facts[0] + "."
        if row["phase"] == "combat" and (forecast := FORECAST.search(state)):
            situation += " " + forecast[0]
        lines.append("Situation: " + situation)

    if row["phase"] == "combat":
        main = moves[row["gold"]]
        prefix = main + ": "
        if reason.startswith(prefix):
            details = reason[len(prefix):]
            for other in dict.fromkeys(moves.values()):
                if other == main:
                    continue
                result, marker, alternative = details.partition(f". {other}: ")
                if other == "end turn" and not marker:
                    result, marker, tail = details.partition(". Ending immediately ")
                    alternative = "Ending immediately " + tail
                if marker:
                    branches = {main: result + ".", other: alternative}
                    # Candidate order is already shuffled in the original prompt.
                    pair = sorted(branches, key=list(moves.values()).index)
                    lines.append(f"Compare: {pair[0]} versus {pair[1]}.")
                    reason = " ".join(f"{move}: {branches[move]}" for move in pair)
                    return "\n".join([*lines, "Payoff: " + reason]), "effects_compared"

    return "\n".join([*lines, "Payoff: " + reason]), "effects_recorded"


def convert(row, source):
    moves = legal_moves(row)
    prompt, cleaning = clean_prompt(row["prompt"], row["phase"])
    if row["prompt"].rpartition(LEGAL)[2] != prompt.rpartition(LEGAL)[2]:
        raise ValueError(f"Cleaning changed legal moves for {row['id']}")
    if source == "tactical14k":
        reasoning = (row.get("evidence") or "").strip()
        if reasoning and [line.partition(":")[0] for line in reasoning.splitlines()] != [
            "Situation", "Compare", "Payoff",
        ]:
            raise ValueError(f"Unexpected tactical structure for {row['id']}")
        origin = "tactical_evidence" if reasoning else "action_only"
    else:
        reasoning, origin = effect_analysis(row, prompt, moves)
    if CONTROL.search(prompt + reasoning) or re.search(r"(?m)^Action:\s*[A-Z]{1,2}\s*$", reasoning):
        raise ValueError(f"Unexpected control or final action in input/evidence for {row['id']}")

    answer = {"role": "assistant", "content": f"Action: {row['gold']}"}
    if reasoning:
        answer["reasoning_content"] = reasoning
    record = {key: row[key] for key in ("id", "seed", "phase", "family", "gold", "equivalent")}
    record.update(source_dataset=source, reason_origin=origin, enable_thinking=bool(reasoning),
                  weight=row.get("weight", 1.0),
                  messages=[{"role": "system", "content": SYSTEM},
                            {"role": "user", "content": prompt}, answer])
    for key in ("source", "target_origin", "tags"):
        if key in row:
            record[key] = row[key]
    return record, cleaning


def native_text(tokenizer, record):
    messages = record["messages"]
    answer = messages[-1]
    mode = record["enable_thinking"]
    context = tokenizer.apply_chat_template(messages[:-1], tokenize=False,
                                            add_generation_prompt=True, enable_thinking=mode)
    full = tokenizer.apply_chat_template(messages, tokenize=False,
                                         add_generation_prompt=False, enable_thinking=mode).removesuffix("\n")
    reasoning = answer.get("reasoning_content", "")
    if not full.startswith(context):
        raise ValueError(f"Training and inference prefixes differ for {record['id']}")
    completion = full[len(context):]
    if mode and (f"<think>\n{reasoning}\n</think>" not in full or "</think>" not in completion):
        raise ValueError(f"Missing supervised thinking span for {record['id']}")
    if not mode and completion != answer["content"] + tokenizer.eos_token:
        raise ValueError(f"Invalid action-only target for {record['id']}")
    if not full.endswith(f"</think>\n\n{answer['content']}{tokenizer.eos_token}"):
        raise ValueError(f"Final action or EOS is outside the expected span for {record['id']}")
    return context, full


def check_batch(tokenizer, batch):
    contexts, full_texts = zip(*(native_text(tokenizer, row) for row in batch))
    ctx_ids = tokenizer(list(contexts), add_special_tokens=False).input_ids
    all_ids = tokenizer(list(full_texts), add_special_tokens=False).input_ids
    for row, prefix, full in zip(batch, ctx_ids, all_ids, strict=True):
        if full[:len(prefix)] != prefix or full[-1] != tokenizer.eos_token_id:
            raise ValueError(f"Token boundaries differ for {row['id']}")
        yield len(prefix), len(full) - len(prefix)


def merge_rows(inputs, audit, conflicts):
    effects = {row["id"]: row for row in inputs["effects49k"]}
    tactical = {row["id"]: row for row in inputs["tactical14k"]}
    if len(effects) != len(inputs["effects49k"]) or len(tactical) != len(inputs["tactical14k"]):
        raise ValueError("An input file has duplicate decisions")
    for sample in effects.keys() | tactical.keys():
        effect, tactic = effects.get(sample), tactical.get(sample)
        if effect is not None and tactic is not None:
            audit["duplicate_decisions"] += 1
            conflict = compare_sources(effect, tactic, audit)
            if conflict:
                conflicts.append(conflict)
            if tactic.get("evidence") and not effect.get("reason"):
                audit["tactical_fills_missing_reason"] += 1
        if tactic is not None and (tactic.get("evidence") or effect is None):
            yield sample, tactic, "tactical14k"
        else:
            yield sample, effect, "effects49k"


def size_report(values):
    if not values:
        return {}
    values.sort()
    return {"p50": values[(len(values) - 1) // 2], "p95": values[(len(values) * 95 - 1) // 100],
            "max": values[-1], "above_2048": sum(x > 2048 for x in values)}


def build_split(inputs, tokenizer, output, split):
    audit, cleaned, origins, coverage = Counter(), Counter(), Counter(), Counter()
    conflicts, batch = [], []
    samples, lengths = {}, {"think": [[], []], "action_only": [[], []]}
    destinations = {kind: output / f"{split}_{kind}.jsonl.gz" for kind in lengths}
    temps = {kind: path.with_suffix(".tmp") for kind, path in destinations.items()}

    def flush(handles):
        for row, (context, target) in zip(batch, check_batch(tokenizer, batch), strict=True):
            kind = "think" if row["enable_thinking"] else "action_only"
            coverage[(kind, row["source_dataset"], row["phase"])] += 1
            lengths[kind][0].append(context + target)
            lengths[kind][1].append(target)
            handles[kind].write(json.dumps(row, ensure_ascii=False) + "\n")
            samples.setdefault((row["source_dataset"], row["phase"], kind), row)
        batch.clear()

    with ExitStack() as stack:
        handles = {kind: stack.enter_context(gzip.open(path, "wt", encoding="utf-8", compresslevel=4))
                   for kind, path in temps.items()}
        for _, original, source in sorted(merge_rows(inputs, audit, conflicts), key=lambda x: x[0]):
            record, cleaning = convert(original, source)
            cleaned.update(cleaning)
            origins[record["reason_origin"]] += 1
            batch.append(record)
            if len(batch) == 256:
                flush(handles)
        if batch:
            flush(handles)

    for kind, path in destinations.items():
        temps[kind].replace(path)
    details = {
        "input_rows": {source: len(rows) for source, rows in inputs.items()},
        "audit": dict(audit),
        "coverage": [{"mode": kind, "source": source, "phase": phase, "rows": count}
                     for (kind, source, phase), count in sorted(coverage.items())],
        "reason_origins": dict(origins),
        "prompt_cleanup": dict(cleaned),
        "lengths": {kind: {"total": size_report(full), "completion": size_report(target)}
                    for kind, (full, target) in lengths.items()},
        "files": {kind: {"name": path.name, "rows": len(lengths[kind][0]), "sha256": digest(path)}
                  for kind, path in destinations.items()},
    }
    return details, list(samples.values()), conflicts


def main():
    from transformers import AutoTokenizer

    revision = (MODEL / "revision.txt").read_text(encoding="utf-8").strip()
    if revision != EXPECTED_REVISION:
        raise ValueError(f"Unexpected model revision {revision}")
    tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    inputs = {split: {source: list(read_rows(directory / f"{split}.jsonl.gz"))
                      for source, directory in SOURCES.items()} for split in ("train", "dev")}
    seeds = {split: {row["seed"] for rows in datasets.values() for row in rows}
             for split, datasets in inputs.items()}
    test_path = ROOT / "a10_benchmark_50" / "seed_manifest.json"
    test = set(json.loads(test_path.read_text(encoding="utf-8"))["seeds"])
    earlier_seeds = {row["seed"] for folder in ("defect_qwen4b_lora_20261130",
                                               "defect_qwen4b_lora_20261130_20k")
                     for row in read_rows(ROOT / folder / "sft_data" / "train.jsonl.gz")}
    if len(test) != 50 or seeds["dev"] & (seeds["train"] | earlier_seeds) or test & set.union(*seeds.values(), earlier_seeds):
        raise ValueError("Training, validation and the 50 fixed test seeds must stay disjoint")

    output = HERE / "data"
    output.mkdir(exist_ok=True)
    report = {
        "model": MODEL_NAME, "revision": revision,
        "tokenizer_config_sha256": digest(MODEL / "tokenizer_config.json"),
        "seed_manifest_sha256": digest(test_path), "seeds": {k: len(v) for k, v in seeds.items()},
        "earlier_sft_seeds_checked": len(earlier_seeds), "test_seeds_excluded": len(test),
        "input_sha256": {source: {split: digest(path / f"{split}.jsonl.gz") for split in seeds}
                         for source, path in SOURCES.items()},
    }
    examples, conflicts = [], []
    for split, datasets in inputs.items():
        print(f"Building and checking {split} data with the pinned tokenizer.", flush=True)
        report[split], preview, differing = build_split(datasets, tokenizer, output, split)
        examples.extend({"split": split, **sample} for sample in preview)
        conflicts.extend({"split": split, **row} for row in differing)
    for name, rows in (("examples.jsonl", examples), ("label_conflicts.jsonl", conflicts)):
        (output / name).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    summary = json.dumps(report, ensure_ascii=False, indent=2) + "\n"
    (output / "manifest.json").write_text(summary, encoding="utf-8")
    print(summary)


if __name__ == "__main__":
    main()
