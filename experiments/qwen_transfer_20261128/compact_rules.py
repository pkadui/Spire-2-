"""Rebuild the same decisions with concise, version-matched card effects and values."""

import argparse
import gzip
import json
from pathlib import Path
import re

from data_transfer import COMPOSITION, Renderer, rule_text, write_rows


VAR = re.compile(r"\{(\w+)(?::(diff\(\)|energyIcons\(\)|starIcons\(\)|plural:[^{}]*))?\}")


def char_limit(lines, limit=1450):
    selected = []
    remaining = limit
    for line in lines:
        if len(line) <= remaining:
            selected.append(line)
            remaining -= len(line) + 3
    return selected


class CompactRenderer:
    def __init__(self, vocab, localization, variables):
        self.renderer = Renderer(vocab, localization)
        self.vocab = vocab
        self.text = json.loads((localization / "cards.json").read_text(encoding="utf-8-sig"))
        self.card_variables = json.loads(variables.read_text(encoding="utf-8"))["cards"]

    def card_effect(self, entity, upgrade, hand):
        key = self.vocab[entity]["key"]
        if not key.startswith("CARD."):
            return None
        template = self.text.get(key[5:] + ".description")
        forms = self.card_variables.get(key, [])
        if not template or not forms:
            return None
        form = forms[min(upgrade, len(forms) - 1)]
        stored = dict(form.get("vars", []))
        values = stored.copy()
        dynamic = hand.get((entity, upgrade), {})
        values.update({k: v for k, v in dynamic.items() if k in stored})

        def to_value(match):
            name, format_spec = match.groups()
            if name not in values:
                return match[0]
            value = values[name]
            if format_spec == "energyIcons()":
                return f"{value:g} energy"
            if format_spec == "starIcons()":
                return f"{value:g} stars"
            if format_spec and format_spec.startswith("plural:"):
                variants = format_spec.removeprefix("plural:").split("|")
                return variants[0 if value == 1 else -1]
            return f"{value:g}"

        effect = rule_text(VAR.sub(to_value, template))
        keywords = form.get("keywords", [])
        keyword_text = f" [{', '.join(keywords)}]" if keywords else ""
        return f"{self.renderer.card(entity, upgrade)}{keyword_text}: {effect}"

    def rules(self, row):
        hand = {(c, u): {"Damage": damage, "Block": block} for c, u, _, _, damage, block in row.get("hand", [])}
        objects = [obj for action in row["c"] for obj in action[1:3] if obj]
        offered = [(obj[1], obj[3]) for obj in objects if obj[0] == 4]
        variants = dict.fromkeys([*offered, *hand, *(tuple(card) for card in row.get("deck", []))])
        cards = [self.card_effect(c, u, hand) for c, u in variants]
        extra = {obj[1] for obj in objects if obj[0] in (5, 6)}
        extra.update(obj[3][1] for obj in objects if obj[0] == 9 and isinstance(obj[3], list) and obj[3][1])
        extra.update(orb[0] for orb in row.get("orb", []))
        extra.update(power[0] for power in row.get("pl", {}).get("p", []))
        effects = [f"{self.renderer.name(c)}: {self.renderer.rules[c]}"
                   for c in sorted(extra) if c in self.renderer.rules]
        return char_limit([COMPOSITION, *filter(None, cards), *effects])

    def render(self, row):
        return {**self.renderer.render(row), "rules": self.rules(row)}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--original", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--traces", type=Path, required=True)
    p.add_argument("--variables", type=Path, required=True)
    p.add_argument("--localization", type=Path, required=True)
    args = p.parse_args()
    vocab = json.loads((args.traces / "vocab.json").read_text(encoding="utf-8"))
    renderer = CompactRenderer(vocab, args.localization, args.variables)
    parts = {}
    requested = {}
    for split in ("train", "dev", "test"):
        with gzip.open(args.original / (split + ".jsonl.gz"), "rt", encoding="utf-8") as handle:
            parts[split] = [json.loads(line) for line in handle]
        for row in parts[split]:
            requested.setdefault(row["seed"], {})[row["index"]] = row
    for seed, decisions in requested.items():
        with gzip.open(args.traces / f"{seed}.jsonl.gz", "rt", encoding="utf-8") as handle:
            next(handle)
            for i, line in enumerate(handle):
                if i not in decisions:
                    continue
                raw = json.loads(line)
                row = decisions.pop(i)
                row["batch_key"] = len(row["state"]) + sum(map(len, row["rules"])) + sum(map(len, row["actions"]))
                row["rules"] = renderer.rules(raw)
        if decisions:
            raise ValueError(f"Unmatched decisions in {seed}")
    args.output.mkdir()
    for name, rows in parts.items():
        write_rows(args.output / (name + ".jsonl.gz"), rows)
    stats = {name: {"rows": len(rows), "rules_chars_mean": sum(sum(map(len, row["rules"])) for row in rows) / len(rows)}
             for name, rows in parts.items()}
    (args.output / "rules_manifest.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(json.dumps(stats), flush=True)


if __name__ == "__main__":
    main()
