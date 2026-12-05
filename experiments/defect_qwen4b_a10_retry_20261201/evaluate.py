"""Replay the interrupted 48.9K A10 evaluation and test three fresh seeds."""
from collections import deque
import gzip
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np

WORK = Path(__file__).resolve().parent
EXPERIMENT = WORK.parent / "defect_qwen4b_effects_20261130"
ADAPTER = EXPERIMENT / "train/adapter.pt"
sys.path.insert(0, str(EXPERIMENT))
import rollout
from effect_data import EffectRenderer

RETRY = ("Q4V0001", "Q4V0008", "Q4V0009", "Q4V0010", "Q4V0011")
FRESH = ("Q4X0000", "Q4X0001", "Q4X0002")
SEEDS = RETRY + FRESH
MAX_DECISIONS = 2000


def save(path, record):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(record, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def summarize(seed, obs, trace, **extra):
    return {"seed": seed, **rollout.terminal(obs, len(trace) >= MAX_DECISIONS),
            "battles_won": obs.combats_won, "actions": trace, **extra}


def play(seeds, model, tokenizer, tokens, game, directory):
    labels = tuple(tokens)
    with rollout.env.VecEnv(len(seeds), labels=True) as engine:
        renderer = EffectRenderer(rollout.make_renderer(engine, game), game)
        active = {i: {"seed": seed, "actions": [], "history": deque(maxlen=6), "deck": "",
                      "max_candidates": 0, "over_old_limit": 0}
                  for i, seed in enumerate(seeds)}
        observations = engine.reset_some({i: rollout.reset_spec(seed) for i, seed in enumerate(seeds)})
        while active:
            batch = []
            actions = [None] * len(seeds)
            for i, state in list(active.items()):
                obs = observations[i]
                seed, trace = state["seed"], state["actions"]
                counters = {key: state[key] for key in ("max_candidates", "over_old_limit")}
                if obs.done or obs.stuck or len(trace) >= MAX_DECISIONS:
                    result = summarize(seed, obs, trace, **counters)
                    try:
                        rollout.verify(result)
                        result["replay_verified"] = True
                    except (ValueError, RuntimeError) as error:
                        result.update(replay_verified=False, replay_error=str(error))
                    save(directory / f"{seed}.json", result)
                    print(json.dumps({k: v for k, v in result.items() if k != "actions"}), flush=True)
                    del active[i]
                    continue
                count = obs.num_actions
                state["max_candidates"] = max(state["max_candidates"], count)
                if count > 128:
                    if state["over_old_limit"] == 0:
                        print(f"{seed} step {len(trace)} floor {obs.floor}: {count} candidates, above old limit of 128", flush=True)
                    state["over_old_limit"] += 1
                if count == 1:
                    actions[i] = 0
                    continue
                raw = rollout.describe(obs, 0, np.zeros(count))
                rendered = renderer.render(raw)
                if count <= 0 or count > len(labels) or len(rendered["actions"]) != count:
                    record = summarize(seed, obs, trace, **counters)
                    record.update(termination="candidate_error", replay_verified=False,
                                  candidates=count, rendered=len(rendered["actions"]), labels=len(labels))
                    save(directory / f"{seed}.json", record)
                    print(json.dumps({k: v for k, v in record.items() if k != "actions"}), flush=True)
                    del active[i]
                    continue
                if not rendered["combat"]:
                    state["deck"] = next((line for line in rendered["state"].splitlines()
                                          if line.startswith("Deck:")), state["deck"])
                legal = labels[:count]
                prompt = rollout.render_prompt(rendered, legal, state["history"], state["deck"])
                batch.append((i, rendered, legal, prompt))
            if batch:
                moves = rollout.predict(model, tokenizer, [row[3] for row in batch],
                                        [row[2] for row in batch], tokens, action_first=True)
                for (i, rendered, _, _), move in zip(batch, moves):
                    actions[i] = move
                    if not rendered["combat"]:
                        active[i]["history"].append(f"floor {observations[i].floor}: {rendered['actions'][move]}")
            for i, state in active.items():
                state["actions"].append(actions[i])
            if active:
                observations = engine.step(actions)


def main():
    started = time.monotonic()
    for split in ("train", "dev"):
        with gzip.open(EXPERIMENT / f"{split}.jsonl.gz", "rt", encoding="utf-8") as source:
            assert not set(SEEDS).intersection(json.loads(line)["seed"] for line in source)
    directory = WORK / "results"
    directory.mkdir(exist_ok=True)
    seeds = [seed for seed in SEEDS if not (directory / f"{seed}.json").is_file()]
    checksum = hashlib.sha256(ADAPTER.read_bytes()).hexdigest()
    if seeds:
        game = rollout.game_setup()
        tokenizer, model = rollout.load_policy(ADAPTER)
        tokens = rollout.label_tokens(tokenizer, rollout.action_labels(tokenizer))
        print(f"Checkpoint {checksum}, {len(tokens)} legal labels, seeds: {seeds}", flush=True)
        play(seeds, model, tokenizer, tokens, game, directory)
    runs = [json.loads((directory / f"{seed}.json").read_text(encoding="utf-8")) for seed in SEEDS]
    save(directory / "summary.json",
         {"game_version": "v0.111.1", "ascension": 10, "adapter_sha256": checksum,
          "decode": "action_first", "retry": RETRY, "fresh": FRESH, "runs": runs,
          "verified_wins": sum(r["win"] and r["replay_verified"] for r in runs),
          "seconds": round(time.monotonic() - started, 1)})


if __name__ == "__main__":
    main()
