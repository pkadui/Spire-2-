"""Generate grounded natural-language targets from AlphaDefect replay facts."""

from collections import Counter, defaultdict
import gzip
import json
import math
import os
from pathlib import Path
import random
import re

import numpy as np
from transformers import AutoTokenizer

from play_base import (CompactRenderer, ROOT, WORK, action_labels, describe, env,
                       render_prompt, reset_spec, write_json)


SOURCE = ROOT / "defect_distill_scale_20261129/teacher"
OUT = WORK / "sft_data"
QUOTAS = {"play": 550, "end_turn": 200, "combat_select": 160, "potion": 90,
          "map": 220, "card_reward": 220, "shop": 160, "rest": 130,
          "macro_select": 120, "reward": 100, "event": 50}
COMBAT = {"play", "end_turn", "combat_select", "potion"}
PURPOSE = {0: ("transform", "transform"), 1: ("exhaust", "exhaust"), 2: ("remove", "remove"),
           3: ("enchant", "enchant"), 4: ("discard", "discard"), 5: ("upgrade", "upgrade")}
ROUTE = re.compile(r"boss in (-?\d+), rest in (-?\d+), shop in (-?\d+), minimum elites (\d+), minimum fights (\d+)$")


def read_replay(seed):
    with gzip.open(SOURCE / (seed + ".jsonl.gz"), "rt", encoding="utf-8") as handle:
        header = json.loads(next(handle))
        rows = list(map(json.loads, handle))
    if (header["seed"] != seed or header["game_version"] != "v0.111.1" or header["ascension"] != 10
            or header["termination"] != "done" or header["stochastic"] or len(rows) != header["steps"]):
        raise ValueError(f"Unexpected source replay: {seed}")
    return rows


def family(row):
    if len(row["c"]) < 2:
        return None
    if not 0 <= row["a"] < len(row["c"]) or row["executed"] != row["a"]:
        raise ValueError("A greedy trajectory has mismatched teacher and executed actions")
    kind = row["c"][row["a"]][0]
    if row["g"][8] or row["d"] == 1:
        return {1: "end_turn", 2: "play", 3: "potion", 5: "combat_select"}.get(kind)
    return {5: "macro_select", 7: "card_reward", 8: "card_reward", 10: "reward",
            12: "event", 13: "rest", 14: "shop", 15: "map"}.get(kind)


def clean_rule(rule):
    return bool(rule and not any(c in rule for c in "{}<>") and len(rule) <= 230)


def explain(row, rendered, style, renderer):
    kind, obj, target, _, price, _, _ = row["c"][row["a"]]
    hp, max_hp, gold, energy = row["g"][2:6]
    base = renderer.renderer
    name = base.entity(obj)
    end_loss = row.get("pl", {}).get("et", [0, 0])[1]
    if style == "play":
        matches = {tuple(c[2:]) for c in row.get("hand", []) if c[:2] == [obj[1], obj[3]] and c[3]}
        if len(matches) != 1:
            return None
        cost, _, damage, block = next(iter(matches))
        if cost < 0 or cost > energy:
            return None
        if block > 0:
            return (f"{name} shows {block} Block and costs {cost} of {energy} energy; ending the turn now forecasts {end_loss:g} HP loss.",
                    {"hand": [obj[1], obj[3], cost, 1, damage, block], "forecast_hp_loss": end_loss})
        if damage > 0 and target and target[0] == 2 and target[2] == 2:
            enemy = next((e for e in row["en"] if e["s"] == target[3] and e["al"]), None)
            if enemy is None:
                return None
            return (f"{name} shows {damage} damage against the chosen slot {enemy['s']}, which has {enemy['hp']} HP and {enemy['b']} Block.",
                    {"hand": [obj[1], obj[3], cost, 1, damage, block], "enemy": enemy})
        effect = renderer.card_effect(obj[1], obj[3], {(obj[1], obj[3]): {"Damage": damage, "Block": block}})
        if clean_rule(effect):
            return (f"{name} costs {cost} of {energy} energy; its displayed effect is {effect.split(': ', 1)[-1]}",
                    {"hand": [obj[1], obj[3], cost, 1, damage, block], "effect": effect})
    if style == "end_turn" and (energy == 0 or end_loss == 0):
        return (f"End the turn with {energy} energy remaining and {end_loss:g} forecast HP loss at the current board state.",
                {"energy": energy, "forecast_hp_loss": end_loss})
    if style in {"combat_select", "macro_select"} and row.get("sel") and row["sel"][0] in PURPOSE:
        purpose, verb = PURPOSE[row["sel"][0]]
        extra = " without playing it" if purpose == "discard" else " in the selection screen"
        return (f"This is a {purpose} selection, so {verb} {name}{extra}.", {"selection": row["sel"], "card": name})
    if style == "potion" and obj:
        rule = base.rules.get(obj[1])
        if clean_rule(rule):
            who = f" on {base.entity(target)}" if target else ""
            return f"Use {name}{who}; its listed effect is {rule}", {"effect": rule, "target": target}
    if style == "map":
        match = ROUTE.search(rendered["actions"][row["a"]])
        if match:
            boss, rest, shop, elites, fights = map(int, match.groups())
            def distance(n, place):
                return f"{place} in {n} floors" if n >= 0 else f"no reachable {place} shown"
            return (f"This route shows {distance(rest, 'rest')}, {distance(shop, 'shop')}, and at least {elites} elites before the next rest.",
                    {"route": [boss, rest, shop, elites, fights]})
    if style == "card_reward":
        if kind == 8 and "skip" in rendered["actions"][row["a"]].lower():
            size = len(row["deck"])
            return f"Skip adding a card to the current {size}-card deck.", {"deck_size": size}
        if kind == 7:
            effect = renderer.card_effect(obj[1], obj[3], {})
            if clean_rule(effect):
                copies = sum(c[0] == obj[1] for c in row["deck"])
                return (f"Add {name} to the deck, which currently has {copies} copies; its listed effect is {effect.split(': ', 1)[-1]}",
                        {"effect": effect, "deck_copies": copies})
    if style == "shop" and 0 < price <= gold:
        item = rendered["actions"][row["a"]].removeprefix("buy ").rsplit(" price ", 1)[0]
        return f"The {price}-gold price for {item} fits the available {gold} gold, a difference of {gold-price}.", {"gold": gold, "price": price}
    if style == "rest":
        option = rendered["actions"][row["a"]].removeprefix("rest site choice ")
        if option.lower() == "rest" and hp < max_hp:
            return f"Use this rest site to recover from {hp}/{max_hp} HP.", {"hp": [hp, max_hp], "rest_choice": option}
        if option.lower() in ("smith", "upgrade"):
            return f"Use the rest site to upgrade a card while at {hp}/{max_hp} HP.", {"hp": [hp, max_hp], "rest_choice": option}
    if style == "reward" and obj and name not in ("", "unknown"):
        return f"Claim the offered reward {name} from the reward screen.", {"reward": obj}
    if style == "event" and obj and obj[0] == 9 and isinstance(obj[3], list) and obj[3][1]:
        relic = base.name(obj[3][1])
        if relic != "unknown":
            return f"Pick the event option listing the relic {relic}.", {"event_reward": obj[3][1]}
    return None


def make_rows(seeds, renderer, labels, quotas, rng):
    options = defaultdict(list)
    cache = {}
    for seed in seeds:
        cache[seed] = read_replay(seed)
        for step, row in enumerate(cache[seed]):
            name = family(row)
            if name in quotas and len(row["c"]) <= len(labels):
                options[name].append((seed, step))
    made = []
    for name, size in quotas.items():
        groups = {a: [key for key in options[name] if cache[key[0]][key[1]]["g"][0] == a] for a in range(3)}
        for group in groups.values():
            rng.shuffle(group)
        accepted = 0
        while accepted < size and any(groups.values()):
            group = groups[accepted % 3]
            if not group:
                group = max(groups.values(), key=len)
            seed, step = group.pop()
            raw = cache[seed][step]
            row = renderer.render(raw)
            facts = explain(raw, row, name, renderer)
            if not facts:
                continue
            reason, evidence = facts
            if not reason.rstrip().endswith(('.', '!', '?')):
                reason += '.'
            probabilities = dict(raw["pr"])
            n = len(raw["c"])
            if (set(probabilities) != set(range(n)) or not all(math.isfinite(p) and 0 <= p <= 1 for p in probabilities.values())
                    or abs(sum(probabilities.values()) - 1) > 1e-5):
                raise ValueError(f"Invalid teacher distribution at {seed}/{step}")
            order = list(range(n))
            rng.shuffle(order)
            shuffled = {**row, "actions": [row["actions"][i] for i in order]}
            option_labels = labels[:n]
            answer = option_labels[order.index(raw["a"])]
            prompt = render_prompt(shuffled, option_labels, [], "")
            if reason.count("\n") or f"\n{answer}: {row['actions'][raw['a']]}" not in prompt:
                raise ValueError("Explanation or action mapping cannot be verified")
            made.append({"id": f"{seed}:{step}", "seed": seed, "step": step, "act": raw["g"][0],
                         "floor": raw["g"][1], "phase": "combat" if name in COMBAT else "macro", "family": name,
                         "prompt": prompt, "completion": f"Reason: {reason}\nAction: {answer}",
                         "gold": answer, "action_index": raw["a"], "action": row["actions"][raw["a"]],
                         "teacher_probability": probabilities[raw["a"]], "evidence": evidence})
            accepted += 1
        if accepted != size:
            raise ValueError(f"Only found {accepted}/{size} grounded decisions for {name}")
    rng.shuffle(made)
    return made


def verify_engine(rows):
    picked = {}
    for row in rows:
        picked.setdefault(row["family"], row)
    requests = defaultdict(dict)
    for row in picked.values():
        requests[row["seed"]][row["step"]] = row
    env.DOTNET = ROOT / "dotnet/dotnet"
    os.environ["STS2_GAME_DIR"] = str(WORK / "game")
    checked = []
    with env.VecEnv(1, labels=False) as engine:
        for seed, items in requests.items():
            recorded = read_replay(seed)
            obs = engine.reset_some({0: reset_spec(seed)})[0]
            for i, raw in enumerate(recorded[:max(items) + 1]):
                if obs.done or obs.stuck or not 0 <= raw["a"] < obs.num_actions:
                    raise ValueError(f"Replay could not reach {seed}/{i}")
                if i in items:
                    view = describe(obs, 0, np.zeros(obs.num_actions, dtype=np.float32))
                    keys = ("d", "g", "c", "hand", "pl", "en", "sel", "rt", "deck")
                    if any(view.get(key) != raw.get(key) for key in keys):
                        raise ValueError(f"Engine disagrees with the recorded state at {seed}/{i}")
                    checked.append(items[i]["id"])
                obs = engine.step([raw["a"]])[0]
    return sorted(checked)


def main():
    source = json.loads((SOURCE / "summary.json").read_text(encoding="utf-8"))
    names = sorted(x["seed"] for x in source["runs"] if x["termination"] == "done" and not x["stochastic"])
    rng = random.Random(304611)
    rng.shuffle(names)
    tokenizer = AutoTokenizer.from_pretrained(WORK / "model", local_files_only=True)
    labels = list(action_labels(tokenizer))
    vocab = json.loads((SOURCE / "vocab.json").read_text(encoding="utf-8"))
    renderer = CompactRenderer(vocab, WORK / "game/res/localization/eng", ROOT / "qwen_transfer_20261128/card_variables.json")
    train = make_rows(names[:96], renderer, labels, QUOTAS, rng)
    dev = make_rows(names[96:120], renderer, labels, {k: 20 if k == "play" else 12 if k == "end_turn" else 8 for k in QUOTAS}, rng)
    assert len(train) == 2000 and Counter(r["phase"] for r in train) == {"combat": 1000, "macro": 1000}
    assert len({r["id"] for r in train + dev}) == len(train) + len(dev)
    assert {r["seed"] for r in train}.isdisjoint(r["seed"] for r in dev)
    checked = verify_engine(train)
    OUT.mkdir()
    for name, rows in (("train", train), ("dev", dev)):
        with gzip.open(OUT / (name + ".jsonl.gz"), "xt", encoding="utf-8") as handle:
            for row in rows:
                handle.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
    report = {"source": str(SOURCE), "game_version": "v0.111.1", "ascension": 10,
              "train": dict(Counter(r["phase"] for r in train)), "dev": dict(Counter(r["phase"] for r in dev)),
              "train_family": dict(Counter(r["family"] for r in train)),
              "train_seeds": sorted({r["seed"] for r in train}), "dev_seeds": sorted({r["seed"] for r in dev}),
              "replayed_decisions": checked, "validated_rows": len(train) + len(dev)}
    write_json(OUT / "manifest.json", report)
    write_json(OUT / "examples.json", [next(r for r in train if r["family"] == name) for name in QUOTAS])
    print(json.dumps({k: v for k, v in report.items() if k != "train_seeds"}), flush=True)


if __name__ == "__main__":
    main()
