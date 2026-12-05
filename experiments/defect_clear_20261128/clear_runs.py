"""Run and label student trajectories and verify an independently played clear."""

import argparse
from collections import Counter
import gzip
import json
import os
from pathlib import Path
import random
import statistics
import sys
import time

import numpy as np
import torch

EXPERIMENT = Path(__file__).resolve().parent
ROOT = EXPERIMENT.parent
ENGINE = ROOT / "game-v0.111.0"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ENGINE / "python"))
sys.path.insert(0, str(ROOT / "qwen_transfer_20261128"))
from data_transfer import Renderer
from eval_defect_online import game_vocabulary, load_reference, record_battle
from play_transfer import predictions
from sts2env import env
from sts2rl.actor import MODE_RUN
from sts2rl.greedy import merged_argmax
from sts2rl.replay import describe
from transfer_policy import Encoder, configure_cuda, make_model


def reset_spec(seed):
    return {"mode": "run", "character": "DEFECT", "ascension": 10, "seed": seed, "route_summary": True}


def write_json(path, value):
    with path.open("x", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2)
        handle.write("\n")


def verify(args, version):
    trace = json.loads(args.replay.read_text(encoding="utf-8"))
    if trace["game_version"] != version or trace["ascension"] != 10 or not trace["student_only"]:
        raise ValueError("Unexpected replay metadata")
    with env.VecEnv(1, labels=True) as engine:
        current = engine.reset_some({0: reset_spec(trace["seed"])})[0]
        for i, action in enumerate(trace["actions"]):
            if current.done or current.stuck or not 0 <= action < current.num_actions:
                raise ValueError(f"Replay diverged at action {i}")
            current = engine.step([action])[0]
    if not current.done or not current.victory or current.stuck:
        raise ValueError("Replay did not reproduce the victory")
    expected = trace["terminal"]
    observed = {"floor": current.floor, "hp": current.hp, "steps": current.steps}
    if observed != expected:
        raise ValueError(f"Victory terminal observation differs: {observed} vs {expected}")
    checked = {"verified": True, "seed": trace["seed"], "game_version": version, "ascension": 10,
               "checkpoint": trace["checkpoint"], "actions": len(trace["actions"]), **observed}
    write_json(args.output, checked)
    print(json.dumps(checked), flush=True)


def run(args, game, version):
    configure_cuda()
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    model_dir = ROOT / "qwen3-0.6b"
    model = make_model(model_dir, checkpoint["kind"])
    model.load_state_dict(checkpoint["state"])
    encoder = Encoder(model_dir, rules=checkpoint["rules"], kind=checkpoint["kind"],
                      max_prefix=checkpoint["max_prefix"])
    del checkpoint
    model.cuda().eval()
    capturing = args.trace_dir is not None
    if capturing:
        args.trace_dir.mkdir()
        _, teacher = load_reference(ROOT / "teacher_audit/student_e_v165018.pt", mode=MODE_RUN)
    else:
        teacher = None
    if args.wins_dir:
        args.wins_dir.mkdir()
    rng = random.Random(7540)
    behavior_rng = random.Random(8912)
    saved = []
    start = time.perf_counter()
    with env.VecEnv(min(args.parallel, args.seeds), labels=True) as engine:
        keys = engine.envs[0].vocab()
        vocab = game_vocabulary(keys, ROOT / "replay_vocab.json", ENGINE / "engine/catalog/v0.111.0/catalog.json")
        renderer = Renderer(vocab, game / "res/localization/eng")
        if capturing:
            write_json(args.trace_dir / "vocab.json", [{**entry, "id": i, "key": keys[i]}
                                                      for i, entry in enumerate(vocab)])
        for wave in range(0, args.seeds, len(engine)):
            active = {i: {"seed": f"{args.seed_prefix}{wave + i:04d}", "battles": [], "active_battle": None,
                          "choices": Counter(), "action_log": [], "trace": []}
                      for i in range(min(len(engine), args.seeds - wave))}
            frames = engine.reset_some({i: reset_spec(row["seed"]) for i, row in active.items()})
            for tick in range(args.max_decisions + 1):
                playable = {}
                for i, obs in frames.items():
                    row = active[i]
                    record_battle(row, obs)
                    if obs.done or obs.stuck or tick == args.max_decisions:
                        stop = "stuck" if obs.stuck else "done" if obs.done else "limit"
                        won = bool(obs.victory and stop == "done")
                        terminal = {"floor": obs.floor, "hp": obs.hp, "steps": obs.steps}
                        row.update(win=won, termination=stop, **terminal)
                        row.pop("active_battle")
                        trace, actions = row.pop("trace"), row.pop("action_log")
                        if capturing:
                            header = {"seed": row["seed"], "game_version": version, "ascension": 10,
                                      "win": won, "termination": stop, "steps": len(trace)}
                            with gzip.open(args.trace_dir / (row["seed"] + ".jsonl.gz"), "xt", encoding="utf-8") as handle:
                                for line in (header, *trace):
                                    handle.write(json.dumps(line, separators=(",", ":"), allow_nan=False) + "\n")
                        if won and args.wins_dir:
                            write_json(args.wins_dir / (row["seed"] + ".json"),
                                       {"seed": row["seed"], "game_version": version, "ascension": 10,
                                        "checkpoint": str(args.checkpoint), "student_only": not capturing,
                                        "terminal": terminal, "actions": actions})
                        print(json.dumps({"seed": row["seed"], "win": won, "floor": obs.floor,
                                          "termination": stop, "hp": obs.hp}), flush=True)
                        saved.append(active.pop(i))
                    elif obs.num_actions < 1:
                        raise ValueError(f"No legal candidate for {row['seed']}")
                    elif obs.num_actions > 1:
                        playable[i] = obs
                if not active:
                    break
                choices = predictions(model, encoder, renderer, playable, rng) if playable else {}
                actions = [None] * len(engine)
                for i, row in active.items():
                    obs = frames[i]
                    selected = choices.get(i, 0)
                    if i in choices:
                        row["choices"]["combat" if obs.in_combat or obs.decision == 1 else "macro"] += 1
                    if capturing:
                        prob = teacher(obs) if obs.num_actions > 1 else np.ones(1, dtype=np.float32)
                        label = merged_argmax(obs, prob)
                        if i in choices and behavior_rng.random() < args.teacher_mix:
                            selected = label
                            row["choices"]["teacher_interventions"] += 1
                        view = describe(obs, label, prob)
                        view["pr"] = [[k, float(p)] for k, p in enumerate(prob)]
                        view["executed"] = selected
                        row["trace"].append(view)
                    if not 0 <= selected < obs.num_actions:
                        raise ValueError(f"Illegal candidate {selected} for {row['seed']}")
                    if args.wins_dir:
                        row["action_log"].append(selected)
                    actions[i] = selected
                next_frames = engine.step(actions)
                frames = {i: next_frames[i] for i in active}
    battle_rows = [b for row in saved for b in row["battles"]]
    report = {"game_version": version, "ascension": 10, "student_only": not capturing,
              "checkpoint": str(args.checkpoint), "seed_count": len(saved), "wins": sum(row["win"] for row in saved),
              "mean_floor": statistics.mean(row["floor"] for row in saved), "teacher_mix": args.teacher_mix,
              "battle_win_rate": statistics.mean(b["won"] for b in battle_rows) if battle_rows else None,
              "seconds": round(time.perf_counter() - start, 2)}
    write_json(args.output, {"summary": report, "runs": sorted(saved, key=lambda row: row["seed"])})
    print(json.dumps(report), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--trace-dir", type=Path)
    parser.add_argument("--wins-dir", type=Path)
    parser.add_argument("--replay", type=Path)
    parser.add_argument("--seeds", type=int, default=96)
    parser.add_argument("--parallel", type=int, default=8)
    parser.add_argument("--seed-prefix", default="QE")
    parser.add_argument("--max-decisions", type=int, default=3000)
    parser.add_argument("--teacher-mix", type=float, default=0.0)
    args = parser.parse_args()
    if args.output.exists() or min(args.seeds, args.parallel, args.max_decisions) < 1:
        parser.error("Use a fresh output and positive budgets")
    if not args.seed_prefix.isascii() or not args.seed_prefix.isalnum():
        parser.error("Use an alphanumeric seed prefix")
    if args.replay is None and args.checkpoint is None:
        parser.error("A rollout requires a policy checkpoint")
    if not 0 <= args.teacher_mix <= 1 or (args.teacher_mix and not args.trace_dir) or (args.trace_dir and args.wins_dir):
        parser.error("Teacher interventions are supported only for training-data collection")
    game = EXPERIMENT / "game"
    version = json.loads((game / "release_info.json").read_text(encoding="utf-8"))["version"]
    if version != "v0.111.1":
        raise ValueError(f"Unexpected game version {version}")
    os.environ["STS2_GAME_DIR"] = str(game)
    env.DOTNET = ROOT / "dotnet/dotnet"
    if args.replay:
        verify(args, version)
    else:
        run(args, game, version)


if __name__ == "__main__":
    main()
