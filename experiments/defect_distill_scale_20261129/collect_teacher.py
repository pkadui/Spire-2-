"""Collect v0.111.1 Defect trajectories with batched native AlphaDefect inference."""

import argparse
from collections import Counter
import gzip
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch

WORK = Path(__file__).resolve().parent
ROOT = WORK.parent
ENGINE = ROOT / "game-v0.111.0"
sys.path[:0] = [str(ROOT), str(ENGINE / "python"), str(ROOT / "qwen_transfer_20261128")]
from eval_defect_online import REFERENCE_CHECKPOINTS, game_vocabulary, record_battle
from sts2env import env
from sts2rl.actor import MODE_RUN
from sts2rl.features import Ragged, collate_ragged
from sts2rl.greedy import merged_argmax
from sts2rl.model import ModelConfig, PolicyValueNet, load_state
from sts2rl.replay import describe
from transfer_policy import configure_cuda


def load_teacher(path):
    with path.open("rb") as handle:
        digest = hashlib.file_digest(handle, "sha256").hexdigest()
    if REFERENCE_CHECKPOINTS.get(digest) != "AlphaDefect student_e_v165018":
        raise ValueError("Expected the checksummed v165018 teacher")
    blob = torch.load(path, map_location="cpu", weights_only=True)
    config = ModelConfig(**blob["config"]["model"])
    model = PolicyValueNet(config).eval()
    load_state(model, blob["state"])
    return model, config


def packed_batch(frames, config):
    modes = np.full(len(frames), MODE_RUN, dtype=np.int64)
    return collate_ragged(Ragged.from_obs(frames, modes), attend=config.macro_attend)


@torch.inference_mode()
def probabilities(frames, model, config, device):
    prediction, _ = model(packed_batch(frames, config).to(device))
    sizes = torch.tensor([frame.num_actions for frame in frames], device=device)
    valid = torch.arange(prediction.shape[1], device=device)[None] < sizes[:, None]
    batch = prediction.float().masked_fill(~valid, -torch.inf).softmax(-1).cpu().numpy()
    return [batch[i, :frame.num_actions] for i, frame in enumerate(frames)]


def new_run(index, prefix):
    seed = f"{prefix}{index:05d}"
    return {"seed": seed, "stochastic": index % 4 == 3, "rng": np.random.default_rng(41219 + index),
            "trace": [], "battles": [], "active_battle": None}


def reset_rows(runs):
    return {slot: {"mode": "run", "character": "DEFECT", "ascension": 10,
                   "seed": run["seed"], "route_summary": True}
            for slot, run in runs.items()}


def write_json(path, value):
    with path.open("x", encoding="utf-8") as handle:
        json.dump(value, handle, ensure_ascii=False, allow_nan=False, indent=2)
        handle.write("\n")


def finish(run, frame, directory, version):
    stop = "stuck" if frame.stuck else "done" if frame.done else "limit"
    summary = {"seed": run["seed"], "stochastic": run["stochastic"], "termination": stop,
               "win": bool(frame.done and frame.victory), "floor": frame.floor, "steps": len(run["trace"])}
    header = {**summary, "game_version": version, "ascension": 10, "policy": "AlphaDefect student_e_v165018"}
    name = directory / (run["seed"] + ".jsonl.gz")
    with gzip.open(name, "xt", encoding="utf-8") as handle:
        for row in (header, *run["trace"]):
            handle.write(json.dumps(row, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, default=512)
    parser.add_argument("--parallel", type=int, default=20)
    parser.add_argument("--seed-prefix", default="SGT")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-decisions", type=int, default=3000)
    parser.add_argument("--check-cpu", action="store_true")
    args = parser.parse_args()
    if min(args.seeds, args.parallel, args.max_decisions) <= 0 or args.output.exists():
        parser.error("Use a fresh output and positive budgets")
    if not args.seed_prefix.isascii() or not args.seed_prefix.isalnum():
        parser.error("Use an alphanumeric seed prefix")
    version = json.loads((WORK / "game/release_info.json").read_text(encoding="utf-8"))["version"]
    if version != "v0.111.1":
        raise ValueError(f"Wrong game version {version}")
    os.environ["STS2_GAME_DIR"] = str(WORK / "game")
    env.DOTNET = ROOT / "dotnet/dotnet"
    configure_cuda()
    torch.set_float32_matmul_precision("highest")
    teacher, config = load_teacher(ROOT / "teacher_audit/student_e_v165018.pt")
    cpu_teacher = None
    if args.check_cpu:
        cpu_teacher, _ = load_teacher(ROOT / "teacher_audit/student_e_v165018.pt")
    teacher.cuda()
    args.output.mkdir()
    completed = []
    started = time.perf_counter()
    max_diff = 0.0
    checked = 0
    rows = Counter()
    with env.VecEnv(min(args.parallel, args.seeds), labels=False) as engine:
        keys = engine.envs[0].vocab()
        vocab = game_vocabulary(keys, ROOT / "replay_vocab.json", ENGINE / "engine/catalog/v0.111.0/catalog.json")
        write_json(args.output / "vocab.json", [{**entry, "id": i, "key": keys[i]} for i, entry in enumerate(vocab)])
        active = {i: new_run(i, args.seed_prefix) for i in range(len(engine))}
        next_index = len(active)
        frames = engine.reset_some(reset_rows(active))
        while active:
            replacement = {}
            for slot, frame in frames.items():
                run = active[slot]
                record_battle(run, frame)
                if frame.done or frame.stuck or len(run["trace"]) == args.max_decisions:
                    result = finish(active.pop(slot), frame, args.output, version)
                    completed.append(result)
                    if len(completed) % 16 == 0 or len(completed) == args.seeds:
                        print(json.dumps({"completed": len(completed), "rows": sum(rows.values()),
                                          "wins": sum(x["win"] for x in completed),
                                          "elapsed": round(time.perf_counter() - started, 2)}), flush=True)
                    if next_index < args.seeds:
                        replacement[slot] = new_run(next_index, args.seed_prefix)
                        next_index += 1
            if not (replacement or active):
                break
            frames = {slot: frames[slot] for slot in active}
            if replacement:
                active.update(replacement)
                frames.update(engine.reset_some(reset_rows(replacement)))
            choices = {i: frame for i, frame in frames.items() if frame.num_actions > 1}
            if choices:
                batch = list(choices.values())
                output = probabilities(batch, teacher, config, "cuda")
                if cpu_teacher is not None and checked < 32:
                    for obs, p in zip(batch, output):
                        cpu = probabilities([obs], cpu_teacher, config, "cpu")[0]
                        max_diff = max(max_diff, float(np.abs(p - cpu).max()))
                        if np.abs(p - cpu).max() > 3e-4:
                            raise ValueError("Batched GPU teacher differs from the single-state CPU teacher")
                        checked += 1
                scores = dict(zip(choices, output))
            else:
                scores = {}
            executed = [None] * len(engine)
            for slot, obs in frames.items():
                if obs.num_actions < 1:
                    raise ValueError(f"No legal action at {active[slot]['seed']}")
                run = active[slot]
                p = scores.get(slot, np.ones(1, dtype=np.float32))
                gold = merged_argmax(obs, p)
                chosen = gold
                if run["stochastic"] and obs.num_actions > 1:
                    sampled = np.power(p.astype(np.float64), 1.0 / 0.7)
                    chosen = int(run["rng"].choice(len(p), p=sampled / sampled.sum()))
                row = describe(obs, gold, p)
                row["pr"] = [[i, float(prob)] for i, prob in enumerate(p)]
                row["executed"] = chosen
                run["trace"].append(row)
                if obs.num_actions > 1:
                    rows["combat" if row["g"][8] or row["d"] == 1 else "macro"] += 1
                executed[slot] = chosen
            following = engine.step(executed)
            frames = {slot: following[slot] for slot in active}
    report = {"game_version": version, "seeds": len(completed), "wins": sum(r["win"] for r in completed),
              "multi_candidate": dict(rows), "seconds": time.perf_counter() - started, "cpu_check_states": checked,
              "max_probability_diff": max_diff, "runs": sorted(completed, key=lambda r:r["seed"])}
    write_json(args.output / "summary.json", report)
    print(json.dumps({k:v for k,v in report.items() if k != "runs"}), flush=True)


if __name__ == "__main__":
    main()
