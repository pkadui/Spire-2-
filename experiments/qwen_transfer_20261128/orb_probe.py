"""Measure the preferred order of Focus and Channel in paired real game states."""

import argparse
import json
import os
from pathlib import Path
import random
import statistics

import torch

from compact_rules import CompactRenderer
from data_transfer import Renderer, get_class_ids
from hp_probe import describe_frame
from play_transfer import ENGINE, EXPERIMENT, ROOT, env, game_vocabulary
from transfer_policy import Encoder, collate, configure_cuda, make_model


FOCUS = "CARD.DEFRAGMENT"
CHANNEL = "CARD.COOLHEADED"


def which_card(view, card):
    return next((i for i, a in enumerate(view["c"]) if a[0] == 2 and a[1][1] == card), None)


def clean_outcome(frame):
    view = describe_frame(frame)
    live = [enemy for enemy in view["en"] if enemy["al"]]
    if len(live) != 1:
        return None
    return live[0]["hp"], frame.hp, view["g"][5], view["g"][7]


def start_focus(engine, spec, zap):
    frame = engine.reset_combat(spec)
    for _ in range(2):
        action = which_card(describe_frame(frame), zap)
        if action is None:
            return None
        frame = engine.step(action)
        if not frame.in_combat or frame.done or frame.stuck:
            return None
    return frame


def staged(engine, spec, order, zap):
    frame = start_focus(engine, spec, zap)
    if frame is None:
        return None
    for card in order:
        action = which_card(describe_frame(frame), card)
        if action is None:
            return None
        frame = engine.step(action)
        if not frame.in_combat or frame.done or frame.stuck:
            return None
    return clean_outcome(frame)


def build(output, count):
    game = EXPERIMENT / "game"
    os.environ["STS2_GAME_DIR"] = str(game)
    env.DOTNET = ROOT / "dotnet/dotnet"
    loc = game / "res/localization/eng"
    cases = []
    with env.Sts2Env(labels=True) as engine:
        keys = engine.vocab()
        ids = [keys.index(key) for key in (FOCUS, CHANNEL)]
        zap = keys.index("CARD.ZAP")
        vocab = game_vocabulary(keys, ROOT / "replay_vocab.json", ENGINE / "engine/catalog/v0.111.0/catalog.json")
        renderer = Renderer(vocab, loc)
        compact = CompactRenderer(vocab, loc, EXPERIMENT / "card_variables.json")
        for i in range(120):
            base = {"seed": f"QC{i:04d}", "character": "DEFECT", "ascension": 10,
                    "encounter": "regular", "max_hp": 75, "hp": 75,
                    "deck": [{"id": "DEFRAGMENT"}, {"id": "COOLHEADED"}, {"id": "DEFEND_DEFECT"},
                             {"id": "ZAP", "upgrades": 1}, {"id": "ZAP", "upgrades": 1}]}
            pair = {}
            observation = None
            for name in ("full", "space"):
                spec = {**base, "relics": ["RUNIC_CAPACITOR"] if name == "space" else []}
                frame = start_focus(engine, spec, zap)
                if frame is None:
                    break
                view = describe_frame(frame)
                indices = [which_card(view, key) for key in ids]
                full = len(view["orb"]) == view["os"]
                if (full != (name == "full") or len(view["orb"]) != 3
                        or None in indices or clean_outcome(frame) is None):
                    break
                comparable = [view[k] for k in ("g", "hand", "orb", "c")]
                comparable.append([(e["n"], e["hp"], e["b"], e["it"]) for e in view["en"]])
                if observation is not None and comparable != observation:
                    break
                observation = comparable
                first = staged(engine, spec, ids, zap)
                second = staged(engine, spec, ids[::-1], zap)
                if first is None or second is None or first[1:] != second[1:]:
                    break
                extra_damage = second[0] - first[0]
                if (name == "full" and extra_damage <= 0) or (name == "space" and extra_damage != 0):
                    break
                row = renderer.render(view)
                pair[name] = {**row, "compact_rules": compact.rules(view), "classes": get_class_ids(view),
                              "p": [0.0] * len(view["c"]), "focus": indices[0], "channel": indices[1],
                              "focus_first_enemy_hp": first[0], "channel_first_enemy_hp": second[0]}
            if len(pair) == 2:
                cases.append({"case": base["seed"], **pair})
            if len(cases) == count:
                break
    if not cases:
        raise RuntimeError("No engine-verified orb-order pairs")
    with output.open("x", encoding="utf-8") as handle:
        json.dump({"cases": cases}, handle, indent=2)
    print(f"Verified {len(cases)} Focus and Channel order pairs")


@torch.inference_mode()
def score(checkpoint, source, output, compact_rules):
    configure_cuda()
    model_dir = ROOT / "qwen3-0.6b"
    weights = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model = make_model(model_dir, weights["kind"])
    model.load_state_dict(weights["state"])
    model.cuda().eval()
    encoder = Encoder(model_dir, rules=weights["rules"], kind=weights["kind"], max_prefix=weights["max_prefix"])
    predictions = []
    for case in json.loads(source.read_text(encoding="utf-8"))["cases"]:
        result = {"case": case["case"]}
        for variant in ("full", "space"):
            row = case[variant]
            if compact_rules or weights.get("rules_format") == "compact":
                row = {**row, "rules": row["compact_rules"]}
            inputs, _, _, orders = collate(encoder.encode([row]), random.Random(case["case"]), "cuda")
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model(*inputs)[0]
                order = orders[0]
                a, b = order.index(row["focus"]), order.index(row["channel"])
                result[variant] = float(torch.sigmoid(logits[a] - logits[b]))
        predictions.append(result)
    report = {"cases": len(predictions), "p_focus_full": statistics.mean(r["full"] for r in predictions),
              "p_focus_space": statistics.mean(r["space"] for r in predictions),
              "prefers_focus_when_order_matters": sum(r["full"] > 0.5 for r in predictions),
              "shift_toward_focus_when_full": sum(r["full"] > r["space"] for r in predictions)}
    with output.open("x", encoding="utf-8") as handle:
        json.dump({"summary": report, "rows": predictions}, handle, indent=2)
    print(json.dumps(report))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--source", type=Path)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--compact-rules", action="store_true")
    parser.add_argument("--count", type=int, default=32)
    args = parser.parse_args()
    if args.checkpoint and args.source:
        score(args.checkpoint, args.source, args.output, args.compact_rules)
    elif args.checkpoint or args.source or args.count < 1:
        parser.error("Scoring needs both --checkpoint and --source. Building needs a positive --count.")
    else:
        build(args.output, args.count)


if __name__ == "__main__":
    main()
