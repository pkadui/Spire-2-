"""Run ten fresh, independently verified Ironclad A0 games with Action40K."""

import hashlib
import json
from pathlib import Path
import sys

WORK = Path(__file__).resolve().parent
EXPERIMENT = WORK.parent
ROOT = EXPERIMENT.parent
sys.path[:0] = [str(EXPERIMENT / "ironclad_zero_shot_20261202"), str(ROOT / "a10_benchmark_50")]
import play as ironclad
import run_benchmark as benchmark
import evaluate
import play_base

COUNT = 10
ASCENSION = 0
NAMESPACE = "JOB:Ironclad:A0:action40k:direct10:20261202"
ALPHABET = "23456789ABCDEFGHJKLMNPQRSTUVWXYZ"


class A0Renderer(ironclad.IroncladRenderer):
    def render(self, raw):
        return self.render_state(raw, ASCENSION)


def seed_batch():
    generated = [hashlib.sha256(f"{NAMESPACE}:{i:04d}".encode("ascii")).digest() for i in range(COUNT)]
    return ["".join(ALPHABET[b & 31] for b in digest[:8]) for digest in generated]


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def play_missing(directory, seeds, tokenizer, model, tokens, game):
    status = [benchmark.seed_result(directory, s) for s in seeds]
    pending = [r["seed"] for r in status if r["termination"] == "missing"]
    if pending:
        benchmark.play_wave(pending, model, tokenizer, tokens, game, directory)
    status = [benchmark.seed_result(directory, s) for s in seeds]
    retry = [r for r in status if not benchmark.complete(r) and r["termination"] != "limit"]
    if retry:
        attempts = WORK / "first_attempt_errors"
        attempts.mkdir(exist_ok=True)
        for r in retry:
            original = directory / f"{r['seed']}.json"
            if original.is_file():
                original.replace(attempts / original.name)
        for start in range(0, len(retry), 5):
            benchmark.play_wave([r["seed"] for r in retry[start:start+5]], model, tokenizer, tokens, game, directory)
    return [benchmark.seed_result(directory, s) for s in seeds]


def main():
    seeds = seed_batch()
    reserved = set(benchmark.spec()["seeds"]) | {ironclad.SEED}
    if len(set(seeds)) != COUNT or set(seeds) & reserved:
        raise ValueError("Expected ten fresh, unique seeds")
    mainline = read(EXPERIMENT / "archive_metadata/MAINLINE.json")
    checkpoint = ROOT / mainline["adapter"]
    if benchmark.sha256(checkpoint) != mainline["adapter_sha256"]:
        raise ValueError("The final adapter does not match the mainline archive")
    config = {"character": "IRONCLAD", "ascension": ASCENSION, "mode": "direct", "game_version": "v0.111.1",
              "namespace": NAMESPACE, "seeds": seeds, "checkpoint": mainline["adapter"],
              "checkpoint_sha256": mainline["adapter_sha256"], "renderer": "same as the prior Ironclad test"}
    config_path = WORK / "config.json"
    if config_path.exists() and read(config_path) != config:
        raise ValueError("Stored results use a different configuration")
    benchmark.save(config_path, config)

    rollout = benchmark.rollout
    original_reset = rollout.reset_spec

    def reset(seed):
        return {**original_reset(seed), "character": "IRONCLAD", "ascension": ASCENSION}

    rollout.chat = ironclad.chat
    rollout.reset_spec = reset
    play_base.reset_spec = reset
    evaluate.EffectRenderer = A0Renderer
    game = rollout.game_setup()
    with rollout.env.VecEnv(1, labels=True) as engine:
        frame = engine.reset_some({0: reset(seeds[0])})[0]
        starter = ironclad.opening(frame, engine.envs[0].vocab())
    print(json.dumps({"config": config, "ironclad_starting_deck": starter}), flush=True)

    local = WORK / "runs"
    local.mkdir(exist_ok=True)
    tokenizer, model = rollout.load_policy(checkpoint)
    tokens = rollout.label_tokens(tokenizer, rollout.action_labels(tokenizer))
    records = play_missing(local, seeds, tokenizer, model, tokens, game)
    metrics = benchmark.describe(records)
    report = {"config": config, "metrics": metrics,
              "runs": [{k: v for k, v in r.items() if k != "actions"} for r in records]}
    benchmark.save(WORK / "summary.json", report)
    print(json.dumps(metrics), flush=True)
    if metrics["completed"] != COUNT:
        raise RuntimeError("Some seeds did not reach a verified ending")


if __name__ == "__main__":
    main()
