"""Evaluate Effects49K and Tactical14K on the existing ten Ironclad A0 seeds."""

from pathlib import Path
import statistics
import sys
import time

import torch

WORK = Path(__file__).resolve().parent
REFERENCE = WORK.parent / "a0_direct10_20261202"
sys.path.insert(0, str(REFERENCE))
import run as a0

benchmark = a0.benchmark
WEIGHTS = ("effects49k", "tactical14k")


def versus(reference, candidate, seeds):
    paired = [{"seed": seed, "reference_floor": reference[seed]["floor"], "candidate_floor": candidate[seed]["floor"],
               "reference_win": reference[seed]["win"], "candidate_win": candidate[seed]["win"]}
              for seed in seeds if benchmark.complete(reference[seed]) and benchmark.complete(candidate[seed])]
    delta = [x["candidate_floor"] - x["reference_floor"] for x in paired]
    return {"n": len(delta), "mean_floor_delta": statistics.mean(delta) if delta else None,
            "deeper": sum(x > 0 for x in delta), "same": sum(x == 0 for x in delta),
            "shallower": sum(x < 0 for x in delta), "runs": paired}


def main():
    original = a0.read(REFERENCE / "summary.json")
    base_config = original["config"]
    seeds = base_config["seeds"]
    if (seeds != a0.seed_batch() or base_config["character"] != "IRONCLAD"
            or base_config["ascension"] != 0 or base_config["mode"] != "direct"
            or original["metrics"]["completed"] != len(seeds)):
        raise ValueError("Unexpected Action40K comparison records")
    definitions = {key: benchmark.CHECKPOINTS[key] for key in WEIGHTS}
    config = {**{k: base_config[k] for k in ("character", "ascension", "mode", "game_version", "seeds", "renderer")},
              "checkpoints": definitions, "reference_checkpoint_sha256": base_config["checkpoint_sha256"]}
    config_path = WORK / "config.json"
    if config_path.exists() and a0.read(config_path) != config:
        raise ValueError("Stored comparison used a different configuration")
    benchmark.save(config_path, config)

    rollout = benchmark.rollout
    original_reset = rollout.reset_spec

    def reset(seed):
        return {**original_reset(seed), "character": "IRONCLAD", "ascension": 0}

    rollout.chat = a0.ironclad.chat
    rollout.reset_spec = reset
    a0.play_base.reset_spec = reset
    a0.evaluate.EffectRenderer = a0.A0Renderer
    game = rollout.game_setup()
    with rollout.env.VecEnv(1, labels=True) as engine:
        a0.ironclad.opening(engine.reset_some({0: reset(seeds[0])})[0], engine.envs[0].vocab())

    scores = {"action40k": original["metrics"]}
    records = {"action40k": {r["seed"]: r for r in original["runs"]}}
    for key, spec in definitions.items():
        source = benchmark.ROOT / spec["path"]
        if benchmark.sha256(source) != spec["sha256"]:
            raise ValueError(f"Unexpected checkpoint for {key}")
        directory = WORK / key
        directory.mkdir(exist_ok=True)
        a0.WORK = directory  # Keep retry records with this weight's own runs.
        local = directory / "runs"
        local.mkdir(exist_ok=True)
        print(f"START {key}", flush=True)
        started = time.monotonic()
        tokenizer, model = rollout.load_policy(source)
        tokens = rollout.label_tokens(tokenizer, rollout.action_labels(tokenizer))
        rows = a0.play_missing(local, seeds, tokenizer, model, tokens, game)
        del model
        torch.cuda.empty_cache()
        scores[key] = benchmark.describe(rows)
        records[key] = {r["seed"]: {k: v for k, v in r.items() if k != "actions"} for r in rows}
        benchmark.save(directory / "summary.json", {"checkpoint": spec, "metrics": scores[key],
                       "seconds": round(time.monotonic()-started, 1), "runs": list(records[key].values())})
        print(f"SUMMARY {key} {scores[key]}", flush=True)
    paired = {f"{key}_vs_action40k": versus(records["action40k"], records[key], seeds) for key in WEIGHTS}
    paired["tactical14k_vs_effects49k"] = versus(records["effects49k"], records["tactical14k"], seeds)
    benchmark.save(WORK/"summary.json", {"config": config, "models": scores, "paired": paired, "runs": records})
    if any(scores[key]["completed"] != len(seeds) for key in WEIGHTS):
        raise RuntimeError("Some games did not reach a verified ending")


if __name__ == "__main__":
    main()
