"""Render paired student inputs from full-probability AlphaDefect v0.111.1 runs."""

import argparse
from collections import Counter
import gzip
import json
import math
from pathlib import Path
import random
import re
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from prepare_defect import render_state


ACTIONS = (
    "invalid", "end turn", "play", "use potion", "discard potion", "select",
    "confirm selection", "take card reward", "card reward alternative", "pick pack",
    "take reward", "leave or skip", "event choice", "rest site choice", "buy",
    "move on map", "take treasure", "skip treasure", "dig",
)
DECISIONS = (
    "invalid", "combat", "card selection", "card reward", "card pack", "rewards",
    "event", "rest site", "shop", "treasure", "crystal sphere", "map",
)
HOLDOUT = {"CARD.TURBO", "CARD.DEFRAGMENT", "CARD.HOLOGRAM"}
LOCALIZATION = {
    "CARD": "cards", "RELIC": "relics", "POTION": "potions", "POWER": "powers", "ORB": "orbs",
}
COMPOSITION = (
    "Channel creates an orb. With all slots occupied, it evokes the oldest orb. "
    "Evoke triggers an orb's active effect. Focus increases orb effectiveness, "
    "except Plasma. Frost gains Block; Lightning damages a random enemy. "
    "Card effects use the displayed in-fight numbers when available."
)


def rule_text(value):
    value = re.sub(r"\[/?[a-zA-Z0-9]+(?:=[^\]]*)?\]", "", value)
    value = re.sub(r"\{\{?(\w+):(?:energyIcons|starIcons)\((\d+)\)\}\}?",
                   lambda match: f"{match[2]} {'energy' if 'energy' in match[0] else 'stars'}", value)
    value = re.sub(r"\{\{?(\w+)(?::[^{}]*)?\}\}?", lambda match: f"<{match[1]}>", value)
    return " ".join(value.split())


class Renderer:
    def __init__(self, vocab, localization):
        self.vocab = vocab
        tables = {
            kind: json.loads((localization / (name + ".json")).read_text(encoding="utf-8-sig"))
            for kind, name in LOCALIZATION.items()
        }
        self.rules = {}
        for i, entry in enumerate(vocab):
            kind, _, key = entry["key"].partition(".")
            table = tables.get(kind, {})
            text = table.get(key + ".description") or table.get(key + ".smartDescription")
            if text:
                self.rules[i] = rule_text(text)
        self.held = {i for i, entity in enumerate(vocab) if entity["key"] in HOLDOUT}
        if len(self.held) != len(HOLDOUT):
            raise ValueError("Missing held-out card IDs")

    def name(self, entity):
        if not 1 < entity < len(self.vocab):
            return "unknown"
        return self.vocab[entity]["name"]

    def card(self, card, upgrades):
        name = self.name(card)
        return name + (f" +{upgrades}" if upgrades else "")

    def entity(self, obj):
        if obj is None:
            return ""
        kind, entity, _, extra = obj
        name = self.name(entity)
        if kind == 2:
            return f"{name} slot {extra}"
        if kind == 4:
            return self.card(entity, extra)
        if kind == 8:
            return f"{name} row {extra[0]} column {extra[1]}"
        if kind == 9 and isinstance(extra, list):
            value, relic = extra
            return " ".join(part for part in (name if entity > 1 else "",
                                             f"amount {value}" if value else "",
                                             self.name(relic) if relic else "") if part)
        return name

    def option(self, action, routes):
        kind, source, target, key, f0, f1, f2 = action
        parts = [ACTIONS[kind], self.entity(source)]
        if target and kind != 15:
            parts.append("target: " + self.entity(target))
        if key:
            parts.append(self.name(key))
        if kind == 14:
            parts.append(f"price {f0}")
        elif kind == 18:
            parts.append(f"cell {f0} {f1} tool {f2}")
        if kind == 15 and target and routes:
            coordinate = tuple(source[3])
            if coordinate in routes:
                _, boss, rest, shop, elites, fights = routes[coordinate]
                parts.append(f"boss in {boss}, rest in {rest}, shop in {shop}, "
                             f"minimum elites {elites}, minimum fights {fights}")
        return " ".join(filter(None, parts))

    def render(self, row):
        act, floor, hp, max_hp, gold, *_ = row["g"]
        combat = bool(row["g"][8] or row["d"] == 1)
        phase = DECISIONS[row["d"]]
        if combat:
            state = render_state(row, self.vocab)
            forecast = row["pl"].get("et")
            if forecast:
                state += f"\nEnd turn forecast: Frost block {forecast[0]}, HP loss {forecast[1]}."
        else:
            cards = Counter(tuple(card) for card in row["deck"])
            deck = ", ".join(f"{self.card(c, u)} x{count}" for (c, u), count in sorted(cards.items()))
            relics = ", ".join(self.name(c) for c, _ in row["rel"])
            potions = ", ".join(self.name(c) for c, _ in row["pot"])
            state = (f"Defect act {act + 1}, floor {floor}, HP {hp}/{max_hp}, gold {gold}.\n"
                     f"Deck: {deck or 'empty'}. Relics: {relics or 'none'}. Potions: {potions or 'none'}.")
        if row.get("sel"):
            purpose, minimum, maximum, count, source = row["sel"]
            purposes = ("transform", "exhaust", "remove", "enchant", "discard", "upgrade", "specific effect")
            state += (f"\nSelect cards: {purposes[purpose] if 0 <= purpose < len(purposes) else 'other'}, "
                      f"min {minimum}, max {maximum}, already selected {count}, source {self.name(source)}.")
        routes = {}
        if row.get("rt") and row["d"] == 11:
            nodes = {tuple(action[1][3]): action[1][1] for action in row["c"] if action[0] == 15}
            ordered = sorted(nodes, key=lambda rc: (rc[1], rc[0]))
            if [nodes[rc] for rc in ordered] == [route[0] for route in row["rt"]]:
                routes = dict(zip(ordered, row["rt"]))
        options = [self.option(action, routes) for action in row["c"]]
        cards = {card[0] for field in ("hand", "deck") for card in row.get(field, [])}
        source_objects = [obj for option in row["c"] for obj in option[1:3] if obj]
        offered = {obj[1] for obj in source_objects if obj[0] == 4}
        if row.get("sel") and row["sel"][-1] in self.held:
            cards.add(row["sel"][-1])
        effects = offered | cards
        effects.update(card[0] for field in ("orb", "rel", "pot") for card in row.get(field, []))
        effects.update(obj[1] for obj in source_objects if obj[0] in (5, 6))
        if row.get("pl"):
            effects.update(power[0] for power in row["pl"]["p"])
        priority = sorted(effects, key=lambda entity: (entity not in offered, entity))
        rules = [f"{self.name(entity)}: {self.rules[entity]}" for entity in priority if entity in self.rules]
        return {"state": f"{phase}\n{state}", "rules": [COMPOSITION, *rules], "actions": options,
                "combat": combat, "heldout": bool((cards | offered) & self.held),
                "heldout_option": bool(offered & self.held)}


def get_class_ids(row):
    # Text replays cannot recover hidden identity. Report strict index agreement as well.
    classes = {}
    return [classes.setdefault(json.dumps(action, separators=(",", ":")), i)
            for i, action in enumerate(row["c"])]


def load_run(path, renderer):
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        header = json.loads(next(handle))
        if (header["game_version"] != "v0.111.1" or header["ascension"] != 10
                or header["seed"] != path.name.split(".")[0]):
            raise ValueError(f"Unexpected game version or difficulty in {path}")
        for index, line in enumerate(handle):
            row = json.loads(line)
            n = len(row["c"])
            if n < 2:
                continue
            probabilities = dict(row["pr"])
            if set(probabilities) != set(range(n)) or not 0 <= row["a"] < n:
                raise ValueError(f"Out-of-range or incomplete action data in {path}:{index + 2}")
            p = [probabilities[i] for i in range(n)]
            if any(not math.isfinite(value) or value < 0 for value in p) or abs(sum(p) - 1) > 1e-5:
                raise ValueError(f"Invalid teacher probabilities in {path}:{index + 2}")
            yield {**renderer.render(row), "seed": header["seed"], "index": index, "gold": row["a"],
                   "p": p, "classes": get_class_ids(row)}


def write_rows(path, rows):
    with gzip.open(path, "xt", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--traces", type=Path, required=True)
    parser.add_argument("--localization", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--train", type=int, default=10000)
    parser.add_argument("--eval-per-group", type=int, default=400)
    args = parser.parse_args()
    paths = sorted(args.traces.glob("*.jsonl.gz"))
    rng = random.Random(17028)
    if args.train < 5 or args.eval_per_group < 1:
        parser.error("Training and evaluation budgets must be positive")
    rng.shuffle(paths)
    if len(paths) < 12:
        parser.error("At least 12 complete runs are required")
    n_eval = max(3, round(len(paths) * 0.1875))
    split = {"train": paths[2 * n_eval:], "dev": paths[:n_eval], "test": paths[n_eval:2 * n_eval]}
    vocab = json.loads((args.traces / "vocab.json").read_text(encoding="utf-8"))
    renderer = Renderer(vocab, args.localization)
    args.output.mkdir()
    metadata = {"heldout_cards": sorted(HOLDOUT), "game_version": "v0.111.1", "splits": {}}
    for name, split_paths in split.items():
        groups = {"combat": [], "macro": [], "heldout": []}
        for path in split_paths:
            for row in load_run(path, renderer):
                if row["heldout"]:
                    groups["heldout"].append(row)
                else:
                    groups["combat" if row["combat"] else "macro"].append(row)
        for rows in groups.values():
            rng.shuffle(rows)
        if name == "train":
            n_macro = args.train // 5
            if len(groups["macro"]) < n_macro or len(groups["combat"]) < args.train - n_macro:
                raise ValueError(f"Insufficient training data: {[(k, len(v)) for k, v in groups.items()]}")
            # Every fifth row is macro, so all nested sample budgets have the same mix.
            chosen = []
            for i in range(n_macro):
                chosen.extend(groups["combat"][4 * i:4 * i + 4])
                chosen.append(groups["macro"][i])
            chosen.extend(groups["combat"][4 * n_macro:args.train - n_macro])
        else:
            chosen = groups["combat"][:args.eval_per_group] + groups["macro"][:args.eval_per_group]
            if name == "test":
                held = sorted(groups["heldout"], key=lambda row: not row["heldout_option"])
                chosen += held[:args.eval_per_group]
            rng.shuffle(chosen)
        write_rows(args.output / (name + ".jsonl.gz"), chosen)
        metadata["splits"][name] = {
            "seeds": sorted(path.name.split(".")[0] for path in split_paths),
            "available": {k: len(v) for k, v in groups.items()}, "selected": len(chosen),
            "combat": sum(row["combat"] for row in chosen),
            "heldout": sum(row["heldout"] for row in chosen),
            "heldout_option": sum(row["heldout_option"] for row in chosen),
        }
    (args.output / "data_manifest.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(metadata, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
