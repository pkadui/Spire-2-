"""Build unique, teacher-labeled combat and deck-strategy examples."""

from collections import Counter, defaultdict
import gzip
import hashlib
import json
import math
import random
import re
import sys

from transformers import AutoTokenizer

from play_base import ROOT, WORK, StrategyRenderer, action_labels, render_prompt, write_json
from deck_strategy import explain_macro, macro_family
from train_sft import chat

PREVIOUS = ROOT / "defect_qwen4b_lora_20261130"
sys.path.append(str(PREVIOUS))
from make_sft_data import COMBAT, SOURCE, explain, family, read_replay, verify_engine


COMBAT_TARGETS = {"play": 5500, "end_turn": 2000, "combat_select": 1600, "potion": 900}
MACRO_TARGETS = {"card_take": 3600, "card_skip": 650, "shop": 1900, "macro_select": 1300,
                 "map": 1200, "rest": 750, "event": 250, "reward": 350}
FILL = ("card_take", "map", "macro_select", "shop", "rest", "card_skip", "reward", "event")
SIMPLE_DAMAGE = re.compile(r"^Deal \d+ damage[.!]?$")


def explain_combat(raw, rendered, name, renderer):
    facts = explain(raw, rendered, name, renderer)
    if not facts:
        return None
    reason, evidence = facts
    reason = reason.rstrip(".!?")
    hand = evidence.get("hand")
    if hand:
        card = renderer.effect(hand[0], hand[1])
        effect = card.split(": ", 1)[-1] if card else ""
        enemy = evidence.get("enemy")
        if enemy and SIMPLE_DAMAGE.fullmatch(effect) and hand[4] >= enemy["hp"] + enemy["b"]:
            reason = f"{reason}, so the displayed hit covers its HP plus Block before other effects"
        elif hand[-1] > 0 and evidence.get("forecast_hp_loss", 0) > 0:
            reason += ", so taking the block can preserve health against that incoming damage"
    elif name == "end_turn" and evidence["energy"] == 0:
        can_play = any(c[0] == 2 for c in raw["c"])
        if not can_play:
            reason += ", with no legal card play left"
    return reason, evidence


def option_families(seeds):
    pools = defaultdict(lambda: defaultdict(list))
    for seed in seeds:
        for step, raw in enumerate(read_replay(seed)):
            if len(raw["c"]) < 2:
                continue
            name = family(raw) if raw["g"][8] or raw["d"] == 1 else macro_family(raw)
            if name in COMBAT_TARGETS or name in MACRO_TARGETS:
                pools[name][raw["g"][0]].append((seed, step, raw))
    return pools


def act_balanced(groups, rng):
    for group in groups.values():
        rng.shuffle(group)
    while any(groups.values()):
        for act in sorted(groups):
            if groups[act]:
                yield groups[act].pop()


def make_row(candidate, name, renderer, tokenizer, labels, rng, seen):
    seed, step, raw = candidate
    n = len(raw["c"])
    if n > len(labels):
        return None
    if raw["a"] != raw["executed"] or not 0 <= raw["a"] < n:
        raise ValueError(f"Invalid teacher action at {seed}:{step}")
    rendered = renderer.render(raw)
    action = rendered["actions"][raw["a"]]
    # Keep one stable decision for identical state/option sets, even across game seeds.
    canonical = "\n".join([rendered["state"], *sorted(rendered["rules"]), *sorted(rendered["actions"])])
    fingerprint = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    if fingerprint in seen:
        return None
    facts = (explain_combat if name in COMBAT else explain_macro)(raw, rendered, name, renderer)
    if not facts:
        return None
    reason, evidence = facts
    probabilities = dict(raw["pr"])
    if (set(probabilities) != set(range(n)) or not all(math.isfinite(p) and 0 <= p <= 1 for p in probabilities.values())
            or abs(sum(probabilities.values()) - 1) > 1e-5):
        raise ValueError(f"Invalid teacher distribution at {seed}:{step}")
    order = list(range(n))
    rng.shuffle(order)
    options = labels[:n]
    answer = options[order.index(raw["a"])]
    equivalent = [options[j] for j, index in enumerate(order) if rendered["actions"][index] == action]
    shuffled = {**rendered, "actions": [rendered["actions"][i] for i in order]}
    prompt = render_prompt(shuffled, options, [], "")
    if "\n" in reason or f"{answer}: {action}" not in prompt.split("\n\nLegal moves:\n", 1)[1].splitlines():
        raise ValueError(f"Bad explanation or action mapping at {seed}:{step}")
    completion = f"Reason: {reason.rstrip('.?!')}.\nAction: {answer}"
    prompt_tokens = len(tokenizer.encode(chat(tokenizer, prompt), add_special_tokens=False))
    completion_tokens = len(tokenizer.encode(completion, add_special_tokens=False)) + 1
    if prompt_tokens + completion_tokens > 2048 or completion_tokens > 104:
        return None
    seen.add(fingerprint)
    return {"id": f"{seed}:{step}", "seed": seed, "step": step, "act": raw["g"][0], "floor": raw["g"][1],
            "phase": "combat" if name in COMBAT else "macro", "family": name, "prompt": prompt,
            "completion": completion, "gold": answer, "equivalent": equivalent,
            "action_index": raw["a"], "action": action, "teacher_probability": probabilities[raw["a"]],
            "prompt_tokens": prompt_tokens, "completion_tokens": completion_tokens, "evidence": evidence}


def build(seeds, targets, renderer, tokenizer, labels, rng, seen):
    pools = option_families(seeds)
    print(json.dumps({"source_seeds": len(seeds), "candidate_counts":
                      {k: sum(map(len, v.values())) for k, v in pools.items()}}), flush=True)
    streams = {name: act_balanced(pools[name], rng) for name in targets}
    output = defaultdict(list)

    def take(name, count):
        for candidate in streams[name]:
            result = make_row(candidate, name, renderer, tokenizer, labels, rng, seen)
            if result:
                output[name].append(result)
                if len(output[name]) >= count:
                    break

    for name, count in targets.items():
        take(name, count)
        print(json.dumps({"family": name, "accepted": len(output[name]), "target": count}), flush=True)
    for order in (tuple(COMBAT_TARGETS), FILL):
        deficit = sum(targets[k] - len(output[k]) for k in order)
        for name in order:
            if not deficit:
                break
            before = len(output[name])
            take(name, before + deficit)
            deficit -= len(output[name]) - before
        if deficit:
            raise ValueError(f"Could not fill {deficit} decisions from {order}")
    rows = [row for group in output.values() for row in group]
    rng.shuffle(rows)
    return rows


def main():
    source = json.loads((SOURCE / "summary.json").read_text(encoding="utf-8"))
    seeds = sorted(x["seed"] for x in source["runs"] if x["termination"] == "done" and not x["stochastic"])
    previous = json.loads((PREVIOUS / "sft_data/manifest.json").read_text(encoding="utf-8"))
    previous_train = set(previous["train_seeds"])
    previous_dev = set(previous["dev_seeds"])
    rng = random.Random(304620)
    rng.shuffle(seeds)
    dev_seeds = [seed for seed in seeds if seed not in previous_train and seed not in previous_dev][:48]
    reserved = {*dev_seeds, *previous_dev}
    train_seeds = [seed for seed in seeds if seed not in reserved]
    tokenizer = AutoTokenizer.from_pretrained(WORK / "model", local_files_only=True)
    labels = list(action_labels(tokenizer))
    vocab = json.loads((SOURCE / "vocab.json").read_text(encoding="utf-8"))
    renderer = StrategyRenderer(vocab, WORK / "game/res/localization/eng", ROOT / "qwen_transfer_20261128/card_variables.json")
    targets = {**COMBAT_TARGETS, **MACRO_TARGETS}
    dev_targets = {key: value // 20 for key, value in targets.items()}
    for first, phase in (("play", COMBAT_TARGETS), ("card_take", MACRO_TARGETS)):
        dev_targets[first] += 500 - sum(dev_targets[key] for key in phase)
    seen = set()
    # Reserve held-out states first so exact duplicate inputs stay out of training.
    dev = build(dev_seeds, dev_targets, renderer, tokenizer, labels, rng, seen)
    train = build(train_seeds, targets, renderer, tokenizer, labels, rng, seen)
    train_counts = Counter(row["phase"] for row in train)
    dev_counts = Counter(row["phase"] for row in dev)
    if (train_counts != {"combat": 10000, "macro": 10000} or dev_counts != {"combat": 500, "macro": 500}
            or len({row["id"] for row in train + dev}) != 21000
            or not {row["seed"] for row in train}.isdisjoint(reserved)):
        raise ValueError("Invalid split or quotas")
    checked = verify_engine(train)
    if len(checked) != len({row["family"] for row in train}):
        raise ValueError("Engine replay did not cover every sampled action family")
    out = WORK / "sft_data"
    staging = WORK / "sft_data_build"
    staging.mkdir()
    for name, rows in (("train", train), ("dev", dev)):
        with gzip.open(staging / f"{name}.jsonl.gz", "xt", encoding="utf-8", compresslevel=5) as handle:
            for row in rows:
                handle.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
    report = {"source": str(SOURCE), "game_version": "v0.111.1", "ascension": 10,
              "train": dict(train_counts), "dev": dict(dev_counts),
              "train_family": dict(Counter(row["family"] for row in train)),
              "dev_family": dict(Counter(row["family"] for row in dev)),
              "train_seeds": sorted({row["seed"] for row in train}),
              "dev_seeds": sorted({row["seed"] for row in dev}),
              "previous_dev_reserved": sorted(previous_dev), "engine_replayed": checked,
              "max_tokens": max(row["prompt_tokens"] + row["completion_tokens"] for row in train + dev),
              "valid_rows": len(train) + len(dev)}
    write_json(staging / "manifest.json", report)
    write_json(staging / "examples.json", [next(row for row in train if row["family"] == name)
                                           for name in targets if any(row["family"] == name for row in train)])
    staging.rename(out)
    print(json.dumps({k: v for k, v in report.items() if not k.endswith("seeds")}), flush=True)


if __name__ == "__main__":
    main()
