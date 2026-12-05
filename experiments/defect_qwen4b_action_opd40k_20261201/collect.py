"""Collect fresh Effect49K decisions with full, aligned AlphaDefect probabilities."""

import argparse
from collections import deque
import gzip
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np

WORK = Path(__file__).resolve().parent
ROOT = WORK.parent
EFFECTS = ROOT / "defect_qwen4b_effects_20261130"
SOURCE = EFFECTS / "train" / "adapter.pt"
SOURCE_SHA = "91de9e297cbd8dcc1e82bf8e55f36ba10eaccd32ecaeca77e59cc08f66ea17af"
MANIFEST = ROOT / "a10_benchmark_50" / "seed_manifest.json"
sys.path.insert(0, str(EFFECTS))
import rollout
from deck_strategy import macro_family
from effect_data import EffectRenderer


def digest(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def archive(path, row):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(row, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def headers(directory):
    for path in sorted(directory.glob("D4A*.jsonl.gz")):
        with gzip.open(path, "rt", encoding="utf-8") as handle:
            yield json.loads(next(handle))


def seed_spec():
    fixed = json.loads(MANIFEST.read_text(encoding="utf-8"))
    if fixed["name"] != "A10-Test50-v1" or fixed["game_version"] != "v0.111.1":
        raise ValueError("Unexpected test or game version")
    return set(fixed["seeds"])


def decision(frame, raw, state, prompt, student, teacher_p):
    actions = raw["c"]
    groups = rollout.equivalence_classes(frame)
    gold = rollout.merged_argmax(frame, teacher_p)
    if not (len(groups) == len(teacher_p) == len(actions) == frame.num_actions):
        raise ValueError("Probabilities and engine actions are misaligned")
    phase = "combat" if raw["g"][8] or raw["d"] == 1 else "macro"
    if phase == "combat":
        family = {1: "end_turn", 2: "play", 3: "potion", 5: "combat_select"}.get(
            actions[gold][0], "combat_other"
        )
    else:
        family = macro_family({**raw, "a": gold}) or "macro_other"
    forecast = raw.get("pl", {}).get("et", [0, 0])[1]
    return {"id": f"{state['seed']}:{len(state['actions'])}", "seed": state["seed"],
            "phase": phase, "family": family, "prompt": prompt, "gold_index": gold,
            "student_index": student, "teacher_probs": teacher_p.tolist(), "equivalence": groups,
            "hp": frame.hp, "floor": frame.floor,
            "student_lethal_end": bool(phase == "combat" and actions[student][0] == 1
                                       and 0 < frame.hp <= forecast)}


def wave(game, policy, teacher, config, seeds, directory, max_steps, smoke):
    tokenizer, model, tokens = policy
    states = {i: {"seed": seed, "rows": [], "actions": [], "history": deque(maxlen=6), "deck": ""}
              for i, seed in enumerate(seeds)}
    completed = []
    with rollout.env.VecEnv(len(seeds), labels=True) as engine:
        renderer = EffectRenderer(rollout.make_renderer(engine, game), game)
        frames = engine.reset_some({i: rollout.reset_spec(seed) for i, seed in enumerate(seeds)})
        while states:
            batch = []
            moves = [None] * len(seeds)
            for i, state in list(states.items()):
                frame = frames[i]
                count = frame.num_actions
                if frame.done or frame.stuck or len(state["actions"]) >= max_steps:
                    record = {"seed": state["seed"], **rollout.terminal(frame, len(state["actions"]) >= max_steps),
                              "selected_decisions": len(state["rows"]), "actions": state["actions"],
                              "source_sha256": SOURCE_SHA, "game_version": "v0.111.1", "ascension": 10}
                    if smoke:
                        rollout.verify(record)
                    rollout.save_jsonl(directory / f"{state['seed']}.jsonl.gz", [record, *state["rows"]])
                    completed.append(record)
                    del states[i]
                    continue
                if count == 1:
                    moves[i] = 0
                    continue
                if not 1 < count <= len(tokens):
                    raise ValueError(f"Unsupported legal action count {count}, seed {state['seed']}")
                raw = rollout.describe(frame, 0, np.zeros(count))
                view = renderer.render(raw)
                if len(view["actions"]) != count:
                    raise ValueError("Renderer changed the legal action count")
                if not view["combat"]:
                    state["deck"] = next((s for s in view["state"].splitlines() if s.startswith("Deck:")), state["deck"])
                options = tuple(tokens)[:count]
                prompt = rollout.render_prompt(view, options, state["history"], state["deck"])
                batch.append((i, raw, view, prompt, options))
            if batch:
                selected = rollout.predict(model, tokenizer, [r[3] for r in batch],
                                           [r[4] for r in batch], tokens, action_first=True)
                distributions = rollout.probabilities([frames[r[0]] for r in batch], teacher, config, "cuda")
                for (i, raw, view, prompt, _), index, distribution in zip(batch, selected, distributions, strict=True):
                    frame, state = frames[i], states[i]
                    state["rows"].append(decision(frame, raw, state, prompt, index, distribution))
                    if not view["combat"]:
                        state["history"].append(f"floor {frame.floor}: {view['actions'][index]}")
                    moves[i] = index
            if states:
                for i, state in states.items():
                    state["actions"].append(moves[i])
                frames = engine.step(moves)
    return completed


def run(args):
    if digest(SOURCE) != SOURCE_SHA:
        raise ValueError("Unexpected Effect49K weights")
    test = seed_spec()
    directory = WORK / ("collect_smoke" if args.smoke else "on_policy")
    directory.mkdir(exist_ok=True)
    existing = list(headers(directory))
    if any(r["source_sha256"] != SOURCE_SHA for r in existing):
        raise ValueError("Stored traces use a different policy")
    assigned = {r["seed"] for r in existing}
    limit = 2 if args.smoke else 320
    prefix = "D4ASM" if args.smoke else "D4A"
    seeds = [f"{prefix}{i:0{8-len(prefix)}d}" for i in range(limit)]
    if test.intersection(seeds):
        raise ValueError("Collection overlaps the fixed A10 test seeds")
    pending = [seed for seed in seeds if seed not in assigned]
    captured = sum(r["selected_decisions"] for r in existing if r["termination"] == "done")
    started = time.monotonic()
    if (args.smoke and pending) or (not args.smoke and captured < args.target):
        game = rollout.game_setup()
        tokenizer, model = rollout.load_policy(SOURCE)
        tokens = rollout.label_tokens(tokenizer, rollout.action_labels(tokenizer))
        teacher, config = rollout.load_teacher(rollout.TEACHER)
        teacher.cuda()
        policy = tokenizer, model, tokens
        for offset in range(0, len(pending), args.parallel):
            new = wave(game, policy, teacher, config, pending[offset:offset + args.parallel], directory,
                       max_steps=16 if args.smoke else 2000, smoke=args.smoke)
            existing.extend(new)
            captured += sum(r["selected_decisions"] for r in new if r["termination"] == "done")
            print(json.dumps({"completed_runs": len(existing), "decisions": captured,
                              "seconds": round(time.monotonic() - started, 1)}), flush=True)
            if captured >= args.target:
                break
    if args.smoke:
        if len(existing) != 2 or not all(r["selected_decisions"] for r in existing):
            raise ValueError("Smoke rollouts did not produce model decisions")
    elif captured < args.target:
        raise RuntimeError(f"Only {captured} decisions on the available seeds")
    archive(directory / "summary.json", {"captured": captured, "runs": len(existing),
            "source_sha256": SOURCE_SHA, "teacher_sha256": digest(rollout.TEACHER),
            "smoke": args.smoke, "seconds": round(time.monotonic() - started, 1)})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", type=int, default=44000)
    parser.add_argument("--parallel", type=int, default=16)
    parser.add_argument("--smoke", action="store_true")
    run(parser.parse_args())
