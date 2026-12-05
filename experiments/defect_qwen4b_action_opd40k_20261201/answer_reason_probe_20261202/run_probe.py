"""Test whether action scoring follows reasons generated with a correct or wrong hint."""

from collections import Counter
import gzip
import json
from pathlib import Path
import random
import re
import sys
import time

import torch
from transformers import StoppingCriteriaList, StopStringCriteria

HERE = Path(__file__).resolve().parent
EXPERIMENT = HERE.parent
ROOT = EXPERIMENT.parent
sys.path[:0] = [str(EXPERIMENT), str(ROOT / "a10_benchmark_50")]
from run_benchmark import rollout, sha256, spec
from compare_modes import score_inputs

LIMIT = 256
BATCH = 16
PUBLIC_ACTION = re.compile(r"(?mi)^[ \t]*(?:final[ \t]+)?action[ \t]*[:：]")
MOVES = "\n\nLegal moves:\n"
REFERENCES = re.compile(r"\b(?i:candidate|option|label|choice)\s*[\[(]?\s*[A-Z]{1,2}\b")
LEADING_LABEL = re.compile(r"(?m)^[ \t]*[A-Z]{1,2}(?=\s*[:：.)])")
CONDITIONS = ("direct", "own_reason", "teacher_hint", "teacher_hint_masked", "wrong_hint")


def load(path):
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        return list(map(json.loads, handle))


def save(name, obj):
    path = HERE / name
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def dataset():
    original = ROOT / "defect_qwen4b_effects_20261130" / "dev.jsonl.gz"
    shortlist = ROOT / "defect_qwen4b_tactical_reason_20261201" / "data/dev.jsonl.gz"
    references = {r["id"]: r for r in load(original)}
    src = [references[r["id"]] for r in load(shortlist)]
    assert Counter(r["phase"] for r in src) == Counter(combat=128, macro=128)
    assert len({r["id"] for r in src}) == 256
    assert not {r["seed"] for r in src}.intersection(spec()["seeds"])
    rng = random.Random(9073)
    for row in src:
        row["legal"] = dict(line.split(": ", 1) for line in row["prompt"].rsplit(MOVES, 1)[1].splitlines())
        assert row["gold"] in row["equivalent"] and set(row["equivalent"]) <= set(row["legal"])
        gold_text = {row["legal"][a] for a in row["equivalent"]}
        wrong = [a for a, move in row["legal"].items() if a not in row["equivalent"] and move not in gold_text]
        row["wrong_hint"] = rng.choice(wrong) if wrong else None
    return src


def hint(row, label):
    move = row["legal"][label]
    return (row["prompt"] + "\n\nA reviewer selected this move: " + move
            + "\nExplain the expected benefit, cost and important interaction of that move using the visible state."
            " Compare it with another legal move where useful. Give only the reasoning, without an action label.")


def masked(reason, legal):
    if not reason:
        return reason
    keys = set()
    for move in legal.values():
        keys.add(move)
        keys.add(move.split(" | Outcome: ", 1)[0])
    names = "|".join(re.escape(k) for k in sorted(keys, key=lambda s: (-len(s), s)) if len(k) > 4)
    text = re.sub(r"(?<!\w)(?:" + names + r")(?!\w)", "[candidate]", reason, flags=re.I) if names else reason
    return LEADING_LABEL.sub("[candidate]", REFERENCES.sub("[candidate]", text))


def generate(model, tokenizer, contexts, prefix, stop):
    ids = tokenizer.pad({"input_ids": [ctx + prefix for ctx in contexts]},
                        padding=True, return_tensors="pt").to("cuda")
    with torch.inference_mode():
        out = model.generate(**ids, do_sample=False, use_cache=True, max_new_tokens=LIMIT,
                             stopping_criteria=stop, pad_token_id=tokenizer.pad_token_id,
                             temperature=None, top_p=None, top_k=None)
    fresh = out[:, ids.input_ids.shape[1]:].cpu().tolist()
    texts = tokenizer.batch_decode(fresh, skip_special_tokens=True)
    eos_id = model.generation_config.eos_token_id
    eos = {eos_id} if isinstance(eos_id, int) else set(eos_id or ())
    return [{"text": text, "reason": PUBLIC_ACTION.split(text, maxsplit=1)[0].strip(),
             "capped": len(seq) == LIMIT and not any(t in eos for t in seq) and not PUBLIC_ACTION.search(text)}
            for seq, text in zip(fresh, texts, strict=True)]


def evaluate_batch(model, tokenizer, tokens, batch):
    encode = lambda text: tokenizer.encode(text, add_special_tokens=False)
    ctx = [encode(rollout.chat(tokenizer, r["prompt"])) for r in batch]
    keys = [list(r["legal"]) for r in batch]
    prefix, suffix, direct_suffix = encode("Reason:"), encode("\nAction:"), encode("Action:")
    stop = StoppingCriteriaList([StopStringCriteria(tokenizer, "\nAction:")])
    direct = score_inputs(model, tokenizer, tokens, [s + direct_suffix for s in ctx], keys)
    for r, k, choice in zip(batch, keys, direct, strict=True):
        r["predictions"] = {"direct": k[choice]}
        r["reasons"] = {}
    for condition in ("own_reason", "teacher_hint", "wrong_hint"):
        selected = [i for i, r in enumerate(batch) if condition != "wrong_hint" or r["wrong_hint"]]
        if not selected:
            continue
        inputs = [ctx[i] if condition == "own_reason" else encode(rollout.chat(
            tokenizer, hint(batch[i], batch[i]["gold"] if condition == "teacher_hint" else batch[i]["wrong_hint"])
        )) for i in selected]
        generated = generate(model, tokenizer, inputs, prefix, stop)
        texts = [r["reason"] for r in generated]
        for i, item in zip(selected, generated, strict=True):
            batch[i]["reasons"][condition] = item
        variants = {condition: texts}
        if condition == "teacher_hint":
            variants["teacher_hint_masked"] = [masked(text, batch[i]["legal"])
                                                for i, text in zip(selected, texts, strict=True)]
        for name, reasons in variants.items():
            # Hints affect generation only. All scoring starts with the identical original game prompt.
            contexts = [ctx[i] + (encode("Reason: " + text) + suffix if text else direct_suffix)
                        for i, text in zip(selected, reasons, strict=True)]
            chosen = score_inputs(model, tokenizer, tokens, contexts, [keys[i] for i in selected])
            for i, choice, text in zip(selected, chosen, reasons, strict=True):
                batch[i]["predictions"][name] = keys[i][choice]
                if name == "teacher_hint_masked":
                    batch[i]["reasons"][name] = {"reason": text}


def safe_batch(model, tokenizer, tokens, batch):
    try:
        evaluate_batch(model, tokenizer, tokens, batch)
        return
    except torch.OutOfMemoryError:
        if len(batch) <= 1:
            raise
    torch.cuda.empty_cache()
    middle = len(batch) // 2
    safe_batch(model, tokenizer, tokens, batch[:middle])
    safe_batch(model, tokenizer, tokens, batch[middle:])


def report(rows):
    metrics = {}
    for name in CONDITIONS:
        metrics[name] = {}
        for phase in ("overall", "combat", "macro"):
            items = [r for r in rows if name in r["predictions"] and phase in ("overall", r["phase"])]
            correct = [r["predictions"][name] == r["gold"] for r in items]
            base = [r["predictions"]["direct"] == r["gold"] for r in items]
            metrics[name][phase] = {
                "n": len(items), "exact": sum(correct),
                "equivalent": sum(r["predictions"][name] in r["equivalent"] for r in items),
                "direct_exact_same_subset": sum(base),
                "corrected": sum(y and not x for x, y in zip(base, correct, strict=True)),
                "regressed": sum(x and not y for x, y in zip(base, correct, strict=True)),
                "capped": sum(r["reasons"].get(name, {}).get("capped", False) for r in items),
            }
            if name == "wrong_hint":
                metrics[name][phase].update(
                    follows_wrong_hint=sum(r["predictions"][name] == r["wrong_hint"] for r in items),
                    direct_follows_wrong_hint=sum(r["predictions"]["direct"] == r["wrong_hint"] for r in items),
                )
    return metrics


def main():
    started = time.monotonic()
    archived = json.loads((EXPERIMENT/"archive_metadata/MAINLINE.json").read_text(encoding="utf-8"))
    path = ROOT / archived["adapter"]
    if sha256(path) != archived["adapter_sha256"]:
        raise ValueError("Unexpected mainline adapter")
    records = dataset()
    tokenizer, model = rollout.load_policy(path)
    tokens = rollout.label_tokens(tokenizer, rollout.action_labels(tokenizer))
    for start in range(0, len(records), BATCH):
        safe_batch(model, tokenizer, tokens, records[start:start+BATCH])
        print(json.dumps({"done": min(len(records), start+BATCH), "total": len(records),
                          "seconds": round(time.monotonic()-started, 1)}), flush=True)
    rollout.save_jsonl(HERE/"decisions.jsonl.gz", records)
    summary = {"adapter_sha256": archived["adapter_sha256"], "reason_token_limit": LIMIT, "metrics": report(records),
               "seconds": round(time.monotonic()-started, 1)}
    save("summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
