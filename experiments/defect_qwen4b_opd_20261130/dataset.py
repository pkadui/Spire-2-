"""Build action-first supervision from teacher and on-policy trajectories."""

import argparse
from collections import Counter
import gzip
import hashlib
import json
import random
import sys

import numpy as np
from transformers import AutoTokenizer

from rollout import (PREVIOUS, ROOT, TEACHER, WORK, action_labels, describe, env, game_setup,
                     label_tokens, load_teacher, make_renderer, merged_argmax, probabilities,
                     render_prompt, reset_spec, save_jsonl, write_json)

# The original generator imports its replay reader from the first experiment.
sys.path.append(str(ROOT / "defect_qwen4b_lora_20261130"))
from build_sft_20k import SOURCE, act_balanced, explain_combat, explain_macro, option_families
from make_sft_data import family
from deck_strategy import macro_family


OLD_ROWS = 20000
NEW_TEACHER_ROWS = 25000
STUDENT_ROWS = 15000
VALIDATION_ROWS = 1000
MOVES = "\n\nLegal moves:\n"


def rows(path):
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        return list(map(json.loads, handle))


def options(prompt):
    text, legal = prompt.rsplit(MOVES, 1)
    return text, dict(line.split(": ", 1) for line in legal.splitlines())


def fingerprint(prompt):
    text, choices = options(prompt)
    # Rule list ordering has no effect on the underlying options or observation.
    base, _, rules = text.partition("\n\nRelevant rules and card effects:\n")
    canonical = "\n".join([base, *sorted(rules.splitlines()), *sorted(choices.values())])
    return hashlib.sha256(canonical.encode()).digest()


def normalize(row, labels, source):
    text, legal = options(row["prompt"])
    translate = dict(zip(legal, labels))
    if len(translate) != len(legal):
        raise ValueError("Not enough legal labels for legacy row")
    reason, action = row["completion"].rsplit("\nAction: ", 1)
    if action != row["gold"] or legal[action] != row["action"] or not reason.startswith("Reason: "):
        raise ValueError(f"Legacy action mismatch {row['id']}")
    prompt = text + MOVES + "\n".join(f"{translate[key]}: {value}" for key, value in legal.items())
    return {"id": row["id"], "seed": row["seed"], "phase": row["phase"], "family": row["family"],
            "prompt": prompt, "gold": translate[action], "equivalent": [translate[k] for k in row["equivalent"]],
            "reason": reason.removeprefix("Reason: "), "source": source, "weight": 1.5 if row["family"] == "card_skip" else 1.0}


def new_example(seed, step, raw, renderer, tokenizer, labels, rng, source, branch=None):
    n = len(raw["c"])
    a = raw["a"] if branch is None else branch["preferred"]
    rendered = renderer.render(raw)
    combat = rendered["combat"]
    classified = {**raw, "a": a, "executed": a}
    name = family(classified) if combat else macro_family(classified)
    name = name or ("combat_other" if combat else "macro_other")
    order = list(range(n))
    rng.shuffle(order)
    chosen = labels[order.index(a)]
    shuffled = {**rendered, "actions": [rendered["actions"][i] for i in order]}
    prompt = render_prompt(shuffled, labels[:n], [], "")
    if len(tokenizer.encode(prompt, add_special_tokens=False)) > 1750:
        return None
    result = (explain_combat if combat else explain_macro)(classified, rendered, name, renderer)
    reason = result[0].rstrip(".!?") + "." if result else None
    if branch is not None:
        other = branch["alternative"]
        reason = (f"Choose {rendered['actions'][a]}. In the engine branches with an identical continuation policy, "
                  f"this choice wins the battle with {branch['hp_after']} HP and {rendered['actions'][other]} loses.")
    if reason and (len(reason) > 440 or "\n" in reason):
        reason = None
    equivalence = raw.get("eq")
    same = [labels[j] for j, i in enumerate(order)
            if (equivalence[i] == equivalence[a] if equivalence else rendered["actions"][i] == rendered["actions"][a])]
    return {"id": f"{seed}:{step}", "seed": seed, "phase": "combat" if combat else "macro", "family": name,
            "prompt": prompt, "gold": chosen, "equivalent": same, "reason": reason,
            "source": source, "weight": 2.5 if branch is not None else 1.5 if name == "card_skip" else 1.0}


def consider(out, candidate, seen):
    if candidate is None:
        return False
    key = fingerprint(candidate["prompt"])
    if key in seen:
        return False
    seen.add(key)
    out.append(candidate)
    return True


def prepare_teacher(game, tokenizer, labels):
    rng = random.Random(310028)
    dev = [normalize(row, labels, "validation") for row in rows(PREVIOUS / "sft_data/dev.jsonl.gz")]
    train = [normalize(row, labels, "teacher_20k") for row in rows(PREVIOUS / "sft_data/train.jsonl.gz")]
    assert len(dev) == VALIDATION_ROWS and len(train) == OLD_ROWS
    known_ids = {r["id"] for r in train + dev}
    seen = {fingerprint(r["prompt"]) for r in train + dev}
    manifest = json.loads((PREVIOUS / "sft_data/manifest.json").read_text())
    forbidden = set(manifest["dev_seeds"]) | set(manifest["previous_dev_reserved"])
    source = json.loads((SOURCE / "summary.json").read_text())
    seeds = [r["seed"] for r in source["runs"] if r["termination"] == "done" and not r["stochastic"] and r["seed"] not in forbidden]
    pools = option_families(sorted(seeds))
    quota = {"play": 15500, "end_turn": 2800, "combat_select": 1200, "potion": 500,
             "card_take": 1800, "card_skip": 300, "shop": 1500, "macro_select": 450, "map": 500,
             "rest": 200, "event": 150, "reward": 100}
    extra = []
    streams = {name: act_balanced(pools[name], rng) for name in quota}
    with env.VecEnv(1, labels=True) as engine:
        renderer = make_renderer(engine, game)

        def sample(name, count):
            before = len(extra)
            for seed, step, raw in streams[name]:
                if f"{seed}:{step}" in known_ids or len(raw["c"]) > len(labels):
                    continue
                consider(extra, new_example(seed, step, raw, renderer, tokenizer, labels, rng, "teacher_extra"), seen)
                if len(extra) - before >= count:
                    break
            return len(extra) - before

        for name, count in quota.items():
            print("teacher", name, sample(name, count), "of", count, flush=True)
        for name in ("shop", "card_take", "map", "play"):
            missing = NEW_TEACHER_ROWS - len(extra)
            if not missing:
                break
            sample(name, missing)
    assert len(extra) == NEW_TEACHER_ROWS, len(extra)
    assert not {r["seed"] for r in train + extra} & forbidden
    save_jsonl(WORK / "dev.jsonl.gz", dev)
    save_jsonl(WORK / "teacher.jsonl.gz", train + extra)


def branch_labels(traces):
    """Replay two first actions and keep only confirmed differences in battle wins."""
    teacher, config = load_teacher(TEACHER)
    import torch
    torch.set_num_threads(2)
    pool = []
    for header, decisions in traces:
        for raw in decisions:
            hp = raw["g"][2]
            forecast = raw.get("pl", {}).get("et", [0, 0])[1]
            if not raw["g"][8] or raw["eq"][raw["a"]] == raw["eq"][raw["executed"]]:
                continue
            if (forecast >= hp and raw["c"][raw["executed"]][0] == 1) or 0 < hp <= 12:
                pool.append((forecast < hp, hp, header, raw))
    random.Random(71235).shuffle(pool)
    pool.sort(key=lambda r: (r[0], r[1]))
    changed = {}
    checked = []
    with env.VecEnv(2, labels=True) as engine:
        for _, _, header, raw in pool[:128]:
            frames = engine.reset_some({i: reset_spec(header["seed"]) for i in range(2)})
            for action in header["actions"][:raw["step"]]:
                frames = engine.step([action, action])
            for o in frames:
                state = describe(o, 0, np.zeros(o.num_actions))
                if any(state.get(k) != raw.get(k) for k in ("g", "c", "hand", "pl", "en", "orb")):
                    raise RuntimeError(f"Branch state mismatch {header['seed']}:{raw['step']}")
            won_before = [o.combats_won for o in frames]
            trial = [raw["a"], raw["executed"]]
            frames = engine.step(trial)
            for _ in range(96):
                pending = [i for i, o in enumerate(frames) if o and o.combats_won == won_before[i] and o.in_combat and not o.done and not o.stuck]
                if not pending:
                    break
                moves = [None, None]
                candidates = [frames[i] for i in pending]
                for i, p in zip(pending, probabilities(candidates, teacher, config, "cpu")):
                    moves[i] = merged_argmax(frames[i], p)
                next_frames = engine.step(moves)
                frames = [new if new is not None else old for old, new in zip(frames, next_frames)]
            wins = [o.combats_won > baseline for o, baseline in zip(frames, won_before)]
            finished = [won or o.done or not o.in_combat for won, o in zip(wins, frames)]
            key = f"{header['seed']}:{raw['step']}"
            checked.append({"id": key, "actions": trial, "wins": wins, "hp": [o.hp for o in frames], "finished": finished})
            if all(finished) and wins[0] != wins[1]:
                index = wins.index(True)
                changed[key] = {"preferred": trial[index], "alternative": trial[1-index], "hp_after": frames[index].hp}
    write_json(WORK / "branches.json", checked)
    print("branch audits", len(checked), "verified win differences", len(changed), flush=True)
    return changed


def assemble(game, tokenizer, labels):
    train = rows(WORK / "teacher.jsonl.gz")
    dev = rows(WORK / "dev.jsonl.gz")
    seen = {fingerprint(r["prompt"]) for r in train + dev}
    traces = []
    for path in sorted((WORK / "on_policy").glob("Q4P*.jsonl.gz")):
        header, *decisions = rows(path)
        if header["termination"] == "done":
            traces.append((header, decisions))
    branches = branch_labels(traces)
    rng = random.Random(61450)
    pool = [(head["seed"], raw) for head, decisions in traces for raw in decisions]
    rng.shuffle(pool)
    pool.sort(key=lambda r: (f"{r[0]}:{r[1]['step']}" not in branches,
                             not (r[1]["d"] in (3, 8)), r[1]["eq"][r[1]["a"]] == r[1]["eq"][r[1]["executed"]]))
    on_policy = []
    with env.VecEnv(1, labels=True) as engine:
        renderer = make_renderer(engine, game)
        for seed, raw in pool:
            if len(raw["c"]) > len(labels):
                continue
            key = f"{seed}:{raw['step']}"
            consider(on_policy, new_example(seed, raw["step"], raw, renderer, tokenizer, labels, rng, "on_policy",
                                             branches.get(key)), seen)
            if len(on_policy) >= STUDENT_ROWS:
                break
    if len(on_policy) != STUDENT_ROWS:
        raise RuntimeError(f"Only {len(on_policy)} unique OPD examples")
    train.extend(on_policy)
    rng.shuffle(train)
    assert len({r["id"] for r in train + dev}) == len(train) + len(dev)
    assert not {r["seed"] for r in train} & {r["seed"] for r in dev}
    report = {"train": len(train), "dev": len(dev), "sources": dict(Counter(r["source"] for r in train)),
              "families": dict(Counter(r["family"] for r in train)),
              "on_policy_families": dict(Counter(r["family"] for r in on_policy)),
              "with_explanation": sum(bool(r["reason"]) for r in train),
              "verified_branches_used": sum(r["weight"] == 2.5 for r in train),
              "train_seeds": sorted({r["seed"] for r in train}), "dev_seeds": sorted({r["seed"] for r in dev})}
    save_jsonl(WORK / "train.jsonl.gz", train)
    write_json(WORK / "manifest.json", report)
    print(json.dumps({k: v for k, v in report.items() if not k.endswith("seeds")}), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("teacher", "assemble"))
    args = p.parse_args()
    tok = AutoTokenizer.from_pretrained(PREVIOUS / "model", local_files_only=True)
    labels = list(label_tokens(tok, action_labels(tok)))[:128]
    if len(labels) < 64:
        raise RuntimeError(f"Too few action tokens: {len(labels)}")
    (prepare_teacher if args.stage == "teacher" else assemble)(game_setup(), tok, labels)
