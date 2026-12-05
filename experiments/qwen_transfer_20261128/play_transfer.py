"""Run distilled policies from the start of a game without teacher fallback."""

import argparse
from collections import Counter
import json
import os
from pathlib import Path
import random
import statistics
import sys
import time

import numpy as np
import torch

from compact_rules import CompactRenderer
from data_transfer import Renderer, get_class_ids
from transfer_policy import Encoder, collate, configure_cuda, make_model, microbatches

ROOT = Path(__file__).resolve().parents[1]
EXPERIMENT = Path(__file__).resolve().parent
ENGINE = ROOT / "game-v0.111.0"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ENGINE / "python"))
from eval_defect_online import game_vocabulary, record_battle
from sts2env import env
from sts2rl.greedy import merged_argmax
from sts2rl.replay import describe


@torch.inference_mode()
def predictions(model, encoder, renderer, frames, rng):
    rows = []
    for i, obs in frames.items():
        view = describe(obs, 0, np.zeros(obs.num_actions, dtype=np.float32))
        row = renderer.render(view)
        if len(row["actions"]) != obs.num_actions:
            raise ValueError("Serialized candidates are not aligned to engine actions")
        rows.append({**row, "slot": i, "p": [0.0] * obs.num_actions, "classes": get_class_ids(view)})
    actions = {}
    for part in microbatches(encoder.encode(rows), 8192, 10):
        inputs, _, _, orders = collate(part, rng, "cuda")
        with torch.autocast("cuda", dtype=torch.bfloat16):
            probabilities = model(*inputs).softmax(-1).tolist()
        for row, order, p in zip(part, orders, probabilities):
            canonical = np.zeros(len(order), dtype=np.float32)
            canonical[order] = p[:len(order)]
            actions[row["slot"]] = merged_argmax(frames[row["slot"]], canonical)
    return actions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seeds", type=int, default=24)
    parser.add_argument("--parallel", type=int, default=8)
    parser.add_argument("--seed-prefix", default="QO")
    parser.add_argument("--max-decisions", type=int, default=3000)
    args = parser.parse_args()
    if args.output.exists() or min(args.seeds, args.parallel, args.max_decisions) < 1:
        parser.error("Use a fresh output file and positive budgets")
    game = EXPERIMENT / "game"
    version = json.loads((game / "release_info.json").read_text(encoding="utf-8"))["version"]
    if version != "v0.111.1":
        raise ValueError(f"Unexpected game version {version}")
    os.environ["STS2_GAME_DIR"] = str(game)
    env.DOTNET = ROOT / "dotnet/dotnet"
    configure_cuda()
    weights = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    model_dir = ROOT / "qwen3-0.6b"
    model = make_model(model_dir, weights["kind"])
    model.load_state_dict(weights["state"])
    model.cuda().eval()
    encoder = Encoder(model_dir, rules=weights["rules"], kind=weights["kind"], max_prefix=weights["max_prefix"])
    saved = []
    start = time.monotonic()
    predicted = Counter()
    rng = random.Random(7540)
    with env.VecEnv(min(args.parallel, args.seeds), labels=True) as engine:
        vocabulary = game_vocabulary(engine.envs[0].vocab(), ROOT / "replay_vocab.json",
                                     ENGINE / "engine/catalog/v0.111.0/catalog.json")
        localization = game / "res/localization/eng"
        if weights.get("rules_format") == "compact":
            renderer = CompactRenderer(vocabulary, localization, EXPERIMENT / "card_variables.json")
        else:
            renderer = Renderer(vocabulary, localization)
        for wave in range(0, args.seeds, len(engine)):
            wave_len = min(len(engine), args.seeds - wave)
            runs = {
                i: {"seed": f"{args.seed_prefix}{wave + i:04d}", "battles": [],
                    "active_battle": None, "choices": Counter()} for i in range(wave_len)
            }
            frames = engine.reset_some({i: {"mode": "run", "character": "DEFECT", "ascension": 10,
                                             "seed": run["seed"], "route_summary": True}
                                        for i, run in runs.items()})
            for tick in range(args.max_decisions + 1):
                playable = {}
                for i, obs in frames.items():
                    run = runs[i]
                    previous = run["active_battle"]
                    record_battle(run, obs)
                    battle = run["active_battle"]
                    if battle is not None and battle is not previous:
                        view = describe(obs, 0, np.zeros(obs.num_actions, dtype=np.float32))
                        battle.update(act=obs.act + 1, room=view["g"][-1])
                    if obs.done or obs.stuck or tick == args.max_decisions:
                        termination = "stuck" if obs.stuck else "done" if obs.done else "decision_limit"
                        run.update(termination=termination, win=obs.victory, floor=obs.floor,
                                   steps=obs.steps, hp=obs.hp, act=obs.act + 1)
                        run.pop("active_battle")
                        saved.append(runs.pop(i))
                        print(json.dumps({k: run[k] for k in ("seed", "termination", "win", "floor", "choices")}),
                              flush=True)
                    elif obs.num_actions <= 0:
                        raise RuntimeError(f"Incomplete nonterminal observation for {run['seed']}")
                    elif obs.num_actions >= 2:
                        playable[i] = obs
                if not runs:
                    break
                choices = predictions(model, encoder, renderer, playable, rng) if playable else {}
                actions = [None] * len(engine)
                for i, run in runs.items():
                    obs = frames[i]
                    chosen = choices.get(i, 0)
                    if not 0 <= chosen < obs.num_actions:
                        raise ValueError(f"Illegal action {chosen} for {run['seed']}")
                    if i in choices:
                        phase = "combat" if obs.in_combat or obs.decision == 1 else "macro"
                        predicted[phase] += 1
                        run["choices"][phase] += 1
                    actions[i] = chosen
                following = engine.step(actions)
                frames = {i: following[i] for i in runs}
    battles = [battle for run in saved for battle in run["battles"]]
    boss_passes = Counter(str(battle["act"]) for battle in battles if battle["room"] == 3 and battle["won"])
    summary = {
        "wins": sum(row["win"] for row in saved), "runs": len(saved), "model_choices": dict(predicted),
        "mean_floor": statistics.mean(row["floor"] for row in saved),
        "termination": dict(Counter(row["termination"] for row in saved)),
        "battle_win_rate": statistics.mean(row["won"] for row in battles) if battles else None,
        "average_net_hp_loss": statistics.mean(row["net_hp_loss"] for row in battles) if battles else None,
        "boss_passes_by_act": dict(boss_passes), "seconds": time.monotonic() - start,
        "game_version": version, "ascension": 10, "method": "student-only",
    }
    with args.output.open("x", encoding="utf-8") as handle:
        json.dump({"summary": summary, "runs": sorted(saved, key=lambda row: row["seed"])}, handle, indent=2)
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
