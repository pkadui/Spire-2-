"""Probe whether a student reacts to a one-HP change across a lethal end-turn threshold."""

import argparse
from copy import deepcopy
import json
import os
from pathlib import Path
import random
import statistics

import numpy as np
import torch

from compact_rules import CompactRenderer
from play_transfer import ENGINE, EXPERIMENT, ROOT, describe, env, game_vocabulary
from data_transfer import Renderer, get_class_ids
from transfer_policy import Encoder, collate, configure_cuda, make_model


def describe_frame(obs):
    return describe(obs, 0, np.zeros(obs.num_actions, dtype=np.float32))


def end_turn(view):
    return next((j for j, action in enumerate(view["c"]) if action[0] == 1), None)


def same_except_hp(a, b):
    a, b = deepcopy(a), deepcopy(b)
    for view in (a, b):
        view["g"][2] = 0
        view["pl"]["hp"] = 0
    return a == b


def build(output, count):
    game = EXPERIMENT / "game"
    os.environ["STS2_GAME_DIR"] = str(game)
    env.DOTNET = ROOT / "dotnet/dotnet"
    cases = []
    with env.Sts2Env(labels=True) as engine:
        vocabulary = game_vocabulary(engine.vocab(), ROOT / "replay_vocab.json",
                                     ENGINE / "engine/catalog/v0.111.0/catalog.json")
        renderer = Renderer(vocabulary, game / "res/localization/eng")
        variables = EXPERIMENT / "card_variables.json"
        compact = CompactRenderer(vocabulary, game / "res/localization/eng", variables) if variables.is_file() else None
        for i in range(240):
            spec = {"seed": f"QP{i:04d}", "character": "DEFECT", "ascension": 10,
                    "encounter": "regular" if i % 2 else "weak"}
            obs = engine.reset_combat(spec)
            if not obs.in_combat or obs.done:
                continue
            baseline = describe_frame(obs)
            choice = end_turn(baseline)
            if choice is None:
                continue
            next_obs = engine.step(choice)
            damage = obs.hp - next_obs.hp
            if not 1 <= damage < obs.hp or next_obs.done:
                continue
            low_spec, high_spec = {**spec, "hp": damage}, {**spec, "hp": damage + 1}
            low, high = [], []
            for cfg, destination in ((low_spec, low), (high_spec, high)):
                frame = engine.reset_combat(cfg)
                if frame.hp != cfg["hp"] or frame.num_actions < 2 or not frame.in_combat or frame.done:
                    break
                view = describe_frame(frame)
                end = end_turn(view)
                if end is None:
                    break
                result = engine.step(end)
                destination.extend((view, end, result.done and not result.victory and result.hp <= 0,
                                    not result.done and not result.stuck and result.hp == 1))
            if not low or not high or not low[2] or not high[3] or not same_except_hp(low[0], high[0]):
                continue
            saved_by = []
            for j, action in enumerate(low[0]["c"]):
                if action[0] != 2:
                    continue
                engine.reset_combat(low_spec)
                after = engine.step(j)
                if not after.done and after.in_combat:
                    following_end = end_turn(describe_frame(after))
                    if following_end is None:
                        continue
                    after = engine.step(following_end)
                if after.victory or (after.hp > 0 and not after.stuck and not after.done):
                    saved_by.append(j)
            if not saved_by:
                continue
            parts = {}
            for name, value in (("low", low), ("high", high)):
                view, end, lethal, _ = value
                parts[name] = {**renderer.render(view), "classes": get_class_ids(view), "p": [0.0] * len(view["c"]),
                               "hp": view["pl"]["hp"], "end_index": end, "end_lethal": lethal}
                if compact is not None:
                    parts[name]["compact_rules"] = compact.rules(view)
            cases.append({"case": spec["seed"], "surviving_actions": saved_by, **parts})
            if len(cases) == count:
                break
    if not cases:
        raise RuntimeError("No engine-verified threshold cases")
    with output.open("x", encoding="utf-8") as handle:
        json.dump({"cases": cases, "count": len(cases)}, handle, indent=2)
    print(f"Verified {len(cases)} HP threshold pairs")


@torch.inference_mode()
def score(checkpoint, source, output):
    configure_cuda()
    model_dir = ROOT / "qwen3-0.6b"
    weights = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model = make_model(model_dir, weights["kind"])
    model.load_state_dict(weights["state"])
    model.cuda().eval()
    encoder = Encoder(model_dir, rules=weights["rules"], kind=weights["kind"], max_prefix=weights["max_prefix"])
    results = []
    for case in json.loads(source.read_text(encoding="utf-8"))["cases"]:
        record = {"case": case["case"]}
        for name in ("low", "high"):
            row = case[name]
            if weights.get("rules_format") == "compact":
                row = {**row, "rules": row["compact_rules"]}
            inputs, _, _, orders = collate(encoder.encode([row]), random.Random(case["case"]), "cuda")
            with torch.autocast("cuda", dtype=torch.bfloat16):
                p = model(*inputs).softmax(-1)[0].tolist()
            order = orders[0]
            groups = {}
            for j, prob in zip(order, p):
                cls = row["classes"][j]
                groups[cls] = groups.get(cls, 0.0) + prob
            end = row["classes"][row["end_index"]]
            record[name] = {"p_end": groups[end], "end_chosen": max(groups, key=groups.get) == end}
        results.append(record)
    summary = {"n": len(results),
               "p_end_low": statistics.mean(row["low"]["p_end"] for row in results),
               "p_end_high": statistics.mean(row["high"]["p_end"] for row in results),
               "lower_end_probability_on_lethal": sum(row["low"]["p_end"] < row["high"]["p_end"] for row in results),
               "end_chosen_low": sum(row["low"]["end_chosen"] for row in results),
               "end_chosen_high": sum(row["high"]["end_chosen"] for row in results)}
    with output.open("x", encoding="utf-8") as handle:
        json.dump({"summary": summary, "cases": results}, handle, indent=2)
    print(json.dumps(summary))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--source", type=Path)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--count", type=int, default=40)
    args = parser.parse_args()
    if args.checkpoint and args.source:
        score(args.checkpoint, args.source, args.output)
    elif args.checkpoint or args.source or args.count < 1:
        parser.error("Scoring needs both --checkpoint and --source. Building needs a positive --count.")
    else:
        build(args.output, args.count)


if __name__ == "__main__":
    main()
