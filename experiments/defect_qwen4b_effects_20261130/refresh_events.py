"""Re-render event rows with resolved data, preserving verified combat branches."""

from collections import Counter, defaultdict
import json
import random

from transformers import AutoTokenizer

from effect_data import (EffectRenderer, OPD, SOURCE, WORK, compare_choice, examples_for_seed, fingerprint,
                         game_setup, macro_reason, make_renderer, pack, rows)
from rollout import PREVIOUS, action_labels, env, label_tokens, save_jsonl, write_json


def main():
    data = {split: rows(WORK / f"{split}.jsonl.gz") for split in ("train", "dev")}
    if (WORK / "event_audit.json").exists():
        return
    report = json.loads((WORK / "manifest.json").read_text())
    definitions = defaultdict(dict)
    output = {}
    for split, samples in data.items():
        output[split] = []
        for row in samples:
            if row["prompt"].startswith("event\n"):
                definitions[row["seed"]][int(row["id"].split(":")[1])] = split
            else:
                output[split].append(row)
    tokenizer = AutoTokenizer.from_pretrained(PREVIOUS / "model", local_files_only=True)
    labels = list(label_tokens(tokenizer, action_labels(tokenizer)))[:128]
    rng = random.Random(832051)
    game = game_setup()
    coverage = Counter()
    preview = None
    seen = {fingerprint(row["prompt"]) for rows_ in output.values() for row in rows_}
    with env.VecEnv(1, labels=True) as engine:
        renderer = EffectRenderer(make_renderer(engine, game), game)
        for seed, selected in sorted(definitions.items()):
            student = seed.startswith("Q4P")
            parent = OPD / "on_policy" if student else SOURCE
            for step, raw, _, _ in examples_for_seed(parent/f"{seed}.jsonl.gz", selected):
                if step not in selected:
                    continue
                view = renderer.render(raw)
                gold = raw["a"]
                alt = compare_choice(raw, gold)
                rationale = macro_reason(raw, gold, alt, view, renderer)
                if not rationale:
                    coverage["unresolved"] += 1
                    continue
                row = pack(seed, step, raw, view, labels, gold, rationale, "on_policy" if student else "teacher",
                           tokenizer, rng)
                if not row or not row["reason"] or fingerprint(row["prompt"]) in seen:
                    coverage["duplicate_or_length"] += 1
                    continue
                seen.add(fingerprint(row["prompt"]))
                output[selected[step]].append(row)
                coverage[selected[step]] += 1
                if selected[step] == "train" and (preview is None or "333 gold" in rationale):
                    preview = row
    for split, samples in output.items():
        rng.shuffle(samples)
        save_jsonl(WORK / f"{split}.jsonl.gz", samples)
    training = output["train"]
    report.update(train=len(training), dev=len(output["dev"]), sources=dict(Counter(r["source"] for r in training)),
                  families=dict(Counter(r["family"] for r in training)),
                  with_reason=dict(Counter(r["phase"] for r in training if r["reason"])))
    (WORK / "manifest.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    examples_path = WORK / "examples.json"
    examples = json.loads(examples_path.read_text())
    examples.pop("event", None)
    if preview:
        examples["event"] = preview
    examples_path.write_text(json.dumps(examples, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    write_json(WORK / "event_audit.json", dict(coverage))
    print(json.dumps({"event_audit": coverage, "train": report["train"], "dev": report["dev"]}), flush=True)


if __name__ == "__main__":
    main()
