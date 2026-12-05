"""Render mechanics and write decision supervision backed by replay observations."""

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import random
import re
import sys
import time

import numpy as np
from transformers import AutoTokenizer

from rollout import (PREVIOUS, ROOT, WORK, action_labels, chat, describe, env, game_setup,
                     label_tokens, make_renderer, render_prompt, reset_spec, save_jsonl, write_json)

OPD = ROOT / "defect_qwen4b_opd_20261130"
sys.path.extend((str(OPD), str(ROOT / "defect_qwen4b_lora_20261130")))
from data_transfer import rule_text
from deck_strategy import detected_roles, macro_family
from make_sft_data import SOURCE, family, read_replay
from dataset import fingerprint, rows


REL_TABLE = ROOT / "game-v0.111.0/engine/Sts2SimServe/ObsPort/sim_tables.json"
ANNOTATIONS = {
    "RELIC.NEW_LEAF": "Transform 1 eligible card. Its replacement is random, changing the mix of attack, block, energy, or draw.",
    "RELIC.ARCANE_SCROLL": "Add 1 random Rare card. Its combat role is unknown until revealed. Deck size increases by 1.",
    "RELIC.CURSED_PEARL": "Gain 333 gold and add Greed, an Eternal, Unplayable Curse. It occupies a draw and cannot be removed or transformed. Gold can buy attack, block, energy, or draw support later.",
}
AXES = {
    "direct damage": "attack", "Lightning": "attack", "Dark": "attack",
    "direct block": "block", "Frost": "block", "energy": "energy", "Plasma": "energy",
    "draw": "draw", "zero-cost recursion": "draw", "opening hand access": "draw",
    "hand retention": "draw",
}
ORB_DEFAULT = {"Lightning": (3, 8), "Frost": (2, 5)}
CHANNEL = re.compile(r"\bChannel (\d+) (Lightning|Frost|Dark|Plasma|Glass)\b", re.I)
PLURAL = re.compile(r"\{(\w+):plural:([^|{}]+)\|((?:\{\}|[^{}])+)\}")
VARIABLE = re.compile(r"\{(\w+)\}")
MECHANICAL = re.compile(r"\b(?:add|gain|lose|obtain|transform|upgrade|downgrade|draw|discard|remove|heal|duplicate|receive)\b", re.I)


def resolve_relic(template, values):
    def plural(match):
        value = values.get(match[1])
        if value is None:
            return match[0]
        return (match[2] if value == 1 else match[3]).replace("{}", str(value))

    text = PLURAL.sub(plural, template)
    text = VARIABLE.sub(lambda m: str(values[m[1]]) if m[1] in values else m[0], text)
    return rule_text(text) if not re.search(r"[<>{}]", text) else None


class EffectRenderer:
    """Decorate the existing renderer without changing its legal action indices."""
    def __init__(self, base, game):
        self.base = base
        self.vocab = base.vocab
        self.names = base.renderer
        loc = game / "res/localization/eng"
        self.events = json.loads((loc / "events.json").read_text(encoding="utf-8-sig"))
        self.relic_text = json.loads((loc / "relics.json").read_text(encoding="utf-8-sig"))
        self.relic_values = json.loads(REL_TABLE.read_text(encoding="utf-8-sig"))["relics"]
        self.event_options = {}
        for key, title in self.events.items():
            if ".options." not in key or not key.endswith(".title"):
                continue
            event = self.events.get(key.split(".", 1)[0] + ".title")
            effect = self.events.get(key.removesuffix(".title") + ".description")
            if event and effect:
                self.event_options[f"{event} · {title}"] = rule_text(effect)

    def title(self, key):
        return self.names.name(key)

    def event_effect(self, move):
        _, source, target, *_ = move
        if not source or source[0] != 9 or not isinstance(source[3], list):
            return None
        _, relic = source[3]
        if relic:
            key = self.vocab[relic]["key"]
            if key in ANNOTATIONS:
                return ANNOTATIONS[key]
            template = self.relic_text.get(key.removeprefix("RELIC.") + ".description")
            if template and not (target and target[0] == 4):
                return resolve_relic(template, dict(self.relic_values.get(key, ())))
        rule = self.event_options.get(self.title(source[1]), "")
        if not MECHANICAL.search(rule) or re.search(r"[<>{}]", rule):
            return None
        if target and target[0] == 4 and self.title(target[1]).lower() not in rule.lower():
            return None
        return rule

    def action_evidence(self, raw, action):
        k, src, target, _, price, *_ = action
        if k == 12:
            return self.event_effect(action)
        if k in (2, 5, 7, 14) and src and src[0] == 4:
            variants = {(c, u): {"Damage": d, "Block": b} for c, u, _, _, d, b in raw.get("hand", ())}
            effect = self.base.card_effect(src[1], src[3], variants)
            if effect:
                return effect.split(": ", 1)[-1]
        if k in (3, 14) and src and src[0] in (5, 6):
            return self.names.rules.get(src[1])
        if k == 14 and price:
            return "Pays gold for a service usable in this shop."
        return None

    def orb_context(self, raw, evidences):
        if not raw.get("pl"):
            return []
        queue = raw.get("orb", [])
        formatted = [self.title(c) for c, _, _ in queue]
        if raw.get("os", 0) <= 0:
            return []
        lines = [
            "Attack, block, energy, draw. Channel fills an empty slot without evoking. "
            "When full, channel evokes the oldest orb before adding the new one.",
            "Lightning passive: random enemy damage at end of turn. Lightning evoke: random enemy damage now. "
            "Frost passive: end-of-turn block. Frost evoke: block now.",
        ]
        if queue and len(queue) >= raw["os"]:
            orb = formatted[0]
            effect = {"Lightning": "random enemy damage", "Glass": "damage to each enemy", "Frost": "block",
                      "Dark": "damage to the enemy with least HP", "Plasma": "energy"}.get(orb)
            if effect:
                lines.append(f"The next channel evokes oldest {orb} for {queue[0][2]} {effect}, then removes its passive.")
        available = {m[2].title() for info in evidences if info for m in CHANNEL.finditer(info)}
        focus = sum(amount for idx, amount in raw["pl"]["p"] if self.vocab[idx]["key"] == "POWER.FOCUS_POWER")
        estimates = [f"{orb} base passive {p}, evoke {e}" for orb, (p, e) in ORB_DEFAULT.items() if orb in available]
        if estimates:
            lines.append("New orb defaults before modifiers: " + ", ".join(estimates) + f". Current Focus {focus}.")
        for enemy in raw.get("en", ()):
            for power, magnitude in enemy["p"]:
                key = self.vocab[power]["key"].removeprefix("POWER.")
                if key == "HARDENED_SHELL_POWER":
                    lines.append(f"Enemy {enemy['s']} cannot lose more than {magnitude} HP per turn from Hardened Shell.")
        return lines

    def render(self, raw):
        r = self.base.render(raw)
        evidence = [self.action_evidence(raw, action) for action in raw["c"]]
        actions = list(r["actions"])
        if raw["d"] == 6:
            actions = [f"{move} | Outcome: {info}" if info else move for move, info in zip(actions, evidence)]
            r["state"] += "\nValue resources by how they support future attack, block, energy, and draw."
        if r["combat"]:
            r["state"] += "\n" + "\n".join(self.orb_context(raw, evidence))
        r.update(actions=actions, evidence=evidence)
        return r


def forecast(raw):
    return raw.get("pl", {}).get("et", [0, 0])[1]


def compare_choice(raw, gold):
    target = raw["c"][gold]
    eq = raw.get("eq")
    options = [i for i, v in enumerate(raw["c"]) if i != gold and v != target and (not eq or eq[i] != eq[gold])]
    if not options:
        return None
    if raw.get("executed") in options:
        return raw["executed"]
    p = raw.get("pr", ())
    scores = dict(p) if p and isinstance(p[0], list) else dict(enumerate(p))
    candidates = [i for i in options if raw["c"][i][0] == 1] if target[0] != 1 else []
    return candidates[0] if candidates else max(options, key=lambda i: scores.get(i, 0))


def axes_changes(before, after):
    """Report observed changes, using hand size instead of guessing how many cards were drawn."""
    if not after:
        return None
    if not after.get("pl") or before["g"][7] != after["g"][7]:
        loss = before["g"][2] - after["g"][2]
        return f"advances past this turn or battle, with {loss:+d} HP lost on this observed branch"
    health = lambda r: sum(e["hp"] for e in r["en"] if e["al"])
    block = after["pl"]["b"] - before["pl"]["b"]
    energy = after["g"][5] - before["g"][5]
    hand = len(after["hand"]) - len(before["hand"])
    return (f"active enemies' total HP {health(before)} to {health(after)}, player block {block:+d}, energy {energy:+d}, "
            f"hand size {hand:+d}, draw pile {before.get('draw', 0)} to {after.get('draw', 0)}. "
            f"Estimated HP loss if ending now: {forecast(after):g} versus {forecast(before):g} before the action")


def combat_reason(raw, gold, alt, rendered, after, alternate):
    if alt is None:
        return None
    advantage = axes_changes(raw, after)
    if not advantage:
        return None
    a, b = rendered["actions"][gold], rendered["actions"][alt]
    result = axes_changes(raw, alternate)
    if result:
        return f"{a}: {advantage}. {b}: {result}."
    if raw["c"][alt][0] == 1:
        return f"{a}: {advantage}. Ending immediately spends no further energy and projects {forecast(raw):g} HP loss."
    return None


def macro_reason(raw, gold, alt, rendered, renderer):
    if alt is None:
        return None
    a, b = [rendered["actions"][i].split(" | Outcome: ", 1)[0] for i in (gold, alt)]
    move = raw["c"][gold]
    kind, src, _, _, price, *_ = move
    other = raw["c"][alt]
    evidence = rendered["evidence"]
    if raw["d"] == 6:
        if not all(evidence) or not evidence[gold] or not evidence[alt]:
            return None
        return f"{a}: {evidence[gold]} Compared with {b}: {evidence[alt]}"
    hp, max_hp, money = raw["g"][2:5]
    size = len(raw.get("deck", []))
    axes = lambda text: tuple(dict.fromkeys(AXES[k] for k in detected_roles(text or "") if k in AXES))
    axis = axes(evidence[gold])
    rival = axes(evidence[alt])
    trade = f"{b} offers {', '.join(rival)}" if rival else b
    if kind == 13 and "rest site choice Rest" == a:
        return f"At {hp}/{max_hp} HP, rest improves survival in the next fight. Compared with {b}, the deck gives up an opportunity to improve attack, block, energy, or draw through an upgrade."
    if kind == 13 and "Smith" in a:
        return f"Smith improves one existing draw without adding a card to the {size}-card deck. Compared with {b}, it keeps current HP at {hp}/{max_hp} until the next fight."
    if kind == 15:
        route = re.search(r"rest in (-?\d+), shop in (-?\d+), minimum elites (\d+), minimum fights (\d+)", a)
        alt_route = re.search(r"rest in (-?\d+), shop in (-?\d+), minimum elites (\d+), minimum fights (\d+)", b)
        if route and alt_route:
            rest, shop, elite, fight = route.groups()
            ar, ass, ae, af = alt_route.groups()
            return (f"At {hp}/{max_hp} HP and {money} gold, compare this route's rest and shop distances "
                    f"({rest}, {shop}) with ({ar}, {ass}) on the other route, where -1 means unavailable. "
                    f"It shows at least {elite} elite and {fight} fights versus {ae} and {af}. "
                    "Rest sites preserve HP or upgrade the deck. Shops can buy attack, block, energy, or draw support.")
    if kind == 8:
        why = f"offers {', '.join(rival)}" if rival else "would add another card to the draw cycle"
        return f"Skip to keep the current {size}-card draw cycle. {b} {why}."
    if kind == 11 and raw["d"] == 8:
        tail = f" and adds {', '.join(rival)} support" if rival else ""
        return f"Leave with {money} gold for later. {b} costs {other[4]} gold{tail}."
    if kind == 14 and "removal" in a.lower():
        return f"Pay {price} gold to remove a card from the {size}-card draw cycle, retaining {money-price} gold. The alternative is {trade}."
    if kind in (7, 14) and axis:
        deck = renderer.base.profile(raw)[1]
        counts = {axis_name: deck[role] for role, axis_name in AXES.items() if role in ("direct damage", "direct block", "draw", "energy")}
        own = ", ".join(f"{counts[k]} listed {k} sources" for k in axis)
        budget = f" Cost {price} gold, leaving {money-price}." if kind == 14 else ""
        extra = f" The deck has {own}." if src and src[0] == 4 else ""
        result = evidence[gold]
        if "<" in result or len(result)>180:
            result = ", ".join(axis)
        return f"{a} provides {result.rstrip('.')}.{extra}{budget} The alternative is {trade}."
    if kind == 5 and raw.get("sel") and src and src[0] == 4:
        purpose = raw["sel"][0]
        card = renderer.names.card(src[1], src[3])
        if purpose in (0, 2):
            verb = "Transform" if purpose == 0 else "Remove"
            change = "changes this draw to a random replacement" if purpose == 0 else "reduces the deck by one draw"
            known = f" It gives up {', '.join(axis)} from this card." if axis else ""
            return f"{verb} {card}; it {change}.{known} The other choice was {b}."
        if purpose == 5 and axis:
            improved = renderer.base.card_effect(src[1], src[3]+1, {})
            if improved and "<" not in improved and len(improved) < 150:
                copies = sum(c[0] == src[1] for c in raw["deck"])
                return f"Upgrade one of {copies} copies. {improved} This improves a draw already in the deck. The alternative is {trade}."
    return None


def examples_for_seed(path, wanted):
    if path.name.startswith("Q4P"):
        head, *ds = rows(path)
        if head["termination"] != "done":
            return
        actions = head["actions"]
        for raw in ds:
            i = raw["step"]
            if len(raw["c"]) > 1:
                yield i, raw, None, actions
    else:
        seed = path.name.removesuffix(".jsonl.gz")
        teacher = read_replay(seed)
        actions = [row["executed"] for row in teacher]
        for i in sorted(wanted):
            after = teacher[i+1] if i + 1 < len(teacher) else None
            yield i, teacher[i], after, actions


def replay_effects(engine, requests):
    results = []
    for start in range(0, len(requests), len(engine)):
        group = requests[start:start+len(engine)]
        frames = engine.reset_some({i: {**reset_spec(seed), "replay": actions[:step]}
                                   for i, (seed, actions, step, raw, move) in enumerate(group)})
        moves = [None] * len(engine)
        for i, (seed, _, step, raw, move) in enumerate(group):
            frame = frames[i]
            state = describe(frame, 0, np.zeros(frame.num_actions))
            if any(state.get(k) != raw.get(k) for k in ("g", "c", "hand", "pl", "en", "orb")):
                raise RuntimeError(f"Replay state mismatch: {seed}:{step}")
            moves[i] = move
        follow = engine.step(moves)
        results.extend(describe(o, 0, np.zeros(o.num_actions)) for o in follow[:len(group)])
    return iter(results)


def pack(seed, step, raw, rendered, labels, answer, reason, source, tokenizer, rng):
    n = len(raw["c"])
    if n > len(labels) or n < 2:
        return None
    order = list(range(n))
    rng.shuffle(order)
    gold = labels[order.index(answer)]
    eq = raw.get("eq")
    equivalent = [labels[j] for j, i in enumerate(order) if (
        eq[i] == eq[answer] if eq else rendered["actions"][i] == rendered["actions"][answer])]
    prompt = render_prompt({**rendered, "actions": [rendered["actions"][i] for i in order]}, labels[:n], [], "")
    length = len(tokenizer.encode(chat(tokenizer, prompt), add_special_tokens=False))
    if length > 1800:
        return None
    if reason and (len(reason) > 670 or len(tokenizer.encode(reason, add_special_tokens=False)) + length > 2036):
        reason = None
    combat = rendered["combat"]
    name = family({**raw, "a": answer, "executed": answer}) if combat else macro_family({**raw, "a": answer})
    name = name or ("combat_other" if combat else "macro_other")
    return {"id": f"{seed}:{step}", "seed": seed, "phase": "combat" if combat else "macro", "family": name,
            "prompt": prompt, "gold": gold, "equivalent": equivalent, "reason": reason, "source": source,
            "weight": 1.5 if name in ("card_skip", "event") else 1.0}


def build(game, tokenizer, labels):
    start = time.perf_counter()
    rng = random.Random(735801)
    by_seed = defaultdict(dict)
    for split, source in (("dev", OPD/"dev.jsonl.gz"), ("train", OPD/"teacher.jsonl.gz")):
        for row in rows(source):
            by_seed[row["seed"]][int(row["id"].split(":")[1])] = split
    student_paths = sorted((OPD/"on_policy").glob("Q4P*.jsonl.gz"))
    paths = [(seed, SOURCE/f"{seed}.jsonl.gz", selected) for seed, selected in sorted(by_seed.items())]
    paths += [(p.name.removesuffix(".jsonl.gz"), p, {}) for p in student_paths]
    output = {"train": [], "dev": []}
    examples = {}
    known = set()
    audits = 0
    odds = 0
    with env.VecEnv(12, labels=True) as engine:
        renderer = EffectRenderer(make_renderer(engine, game), game)
        for index, (seed, path, selected) in enumerate(paths):
            student = seed.startswith("Q4P")
            for_batch = list(examples_for_seed(path, selected))
            if student:
                # Sample across all completed student seeds and emphasize policy disagreements.
                rng.shuffle(for_batch)
                for_batch.sort(key=lambda x: (x[1]["eq"][x[1]["a"]] == x[1]["eq"][x[1]["executed"]], x[1]["d"] == 1))
                for_batch = for_batch[:100]
            requests = []
            packing = []
            for step, raw, after, actions in for_batch:
                if len(raw["c"]) > len(labels) or len(raw["c"]) < 2:
                    continue
                gold = raw["a"]
                render = renderer.render(raw)
                if raw["d"] == 6 and not all(render["evidence"]):
                    continue  # Exclude event rows with an unresolved reward or cost.
                alt = compare_choice(raw, gold)
                pairs = [False, False]
                if render["combat"] and alt is not None:
                    if student:
                        requests.append((seed, actions, step, raw, gold))
                        pairs[0] = True
                    if raw["c"][alt][0] != 1 and (student or raw["c"][gold][0] == 1 and step < 360 and step % 3 == 0):
                        requests.append((seed, actions, step, raw, alt))
                        pairs[1] = True
                packing.append((step, raw, render, gold, alt, after, pairs))
            following = replay_effects(engine, requests) if requests else iter(())
            audits += len(requests)
            for step, raw, render, gold, alt, after, pair in packing:
                if pair[0]:
                    after = next(following)
                alternate = next(following) if pair[1] else None
                reason = (combat_reason(raw, gold, alt, render, after, alternate) if render["combat"]
                          else macro_reason(raw, gold, alt, render, renderer))
                key = "train" if student else selected[step]
                row = pack(seed, step, raw, render, labels, gold, reason, "on_policy" if student else "teacher", tokenizer, rng)
                if not row or (key == "train" and fingerprint(row["prompt"]) in known):
                    continue
                output[key].append(row)
                if key == "train":
                    known.add(fingerprint(row["prompt"]))
                if reason and row["family"] in ("event", "play", "end_turn", "shop", "card_skip"):
                    examples.setdefault(row["family"], row)
            if index % 32 == 0:
                print(json.dumps({"seeds": index+1, "train": len(output["train"]), "dev": len(output["dev"]),
                                  "branches": audits, "seconds": round(time.perf_counter()-start, 2)}), flush=True)
    train, dev = output["train"], output["dev"]
    # Some held-out observations match states from another seed. Remove those from training.
    fingerprints = {fingerprint(row["prompt"]) for row in dev}
    train = [row for row in train if fingerprint(row["prompt"]) not in fingerprints]
    assert len(train) > 30000 and len(dev) > 800
    assert not {r["seed"] for r in train} & {r["seed"] for r in dev}
    rng.shuffle(train)
    save_jsonl(WORK / "train.jsonl.gz", train)
    save_jsonl(WORK / "dev.jsonl.gz", dev)
    report = {"train": len(train), "dev": len(dev), "sources": dict(Counter(r["source"] for r in train)),
              "families": dict(Counter(r["family"] for r in train)),
              "with_reason": dict(Counter(r["phase"] for r in train if r["reason"])),
              "effect_branches": audits, "seconds": round(time.perf_counter()-start, 2)}
    write_json(WORK / "examples.json", examples)
    write_json(WORK / "manifest.json", report)
    print(json.dumps(report), flush=True)


def preflight(game):
    trace = json.loads((PREVIOUS / "sft_Q4S0001/replay.json").read_text())
    actions = trace["actions"]
    samples = {}
    with env.VecEnv(2, labels=True) as engine:
        renderer = EffectRenderer(make_renderer(engine, game), game)
        for step in (0, 4, 127, 164):
            obs = engine.reset_some({0: {**reset_spec(trace["seed"]), "replay": actions[:step]}})[0]
            raw = describe(obs, 0, np.zeros(obs.num_actions))
            rendered = renderer.render(raw)
            after = next(replay_effects(engine, [(trace["seed"], actions, step, raw, actions[step])]))
            if step == 0:
                for expected, action in zip(("Transform 1 eligible card", "random Rare card", "333 gold and add Greed"), rendered["actions"]):
                    assert expected in action, rendered["actions"]
                assert after["g"][4] - raw["g"][4] == 333
                samples[step] = rendered["actions"]
            else:
                assert rendered["actions"][actions[step]] == "play Zap", (step, rendered["actions"])
                samples[step] = {"input": rendered["state"], "replay_effect": axes_changes(raw, after)}
                if step == 127:
                    assert "oldest Glass" in rendered["state"] and "total HP 56 to 52" in samples[step]["replay_effect"]
                if step == 164:
                    assert "oldest Frost" in rendered["state"] and forecast(raw) == 1 and forecast(after) == 0
    write_json(WORK / "mechanics_check.json", samples)
    print("Fixed event and all three Zap outcomes checked against v0.111.1", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    game = game_setup()
    if args.check:
        preflight(game)
        sys.exit()
    tokenizer = AutoTokenizer.from_pretrained(PREVIOUS / "model", local_files_only=True)
    labels = list(label_tokens(tokenizer, action_labels(tokenizer)))[:128]
    build(game, tokenizer, labels)
