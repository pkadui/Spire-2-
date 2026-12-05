"""Generate same-turn tactical evidence using isolated game-engine branches."""
import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass, field
import json
from math import comb
import random
import re
from pathlib import Path
import sys
import time

import numpy as np
import torch

WORK = Path(__file__).resolve().parent
ROOT = WORK.parent
EFFECTS = ROOT / "defect_qwen4b_effects_20261130"
ORDER = ROOT / "defect_qwen4b_reason_order_20261130"
OPD = ROOT / "defect_qwen4b_opd_20261130"
sys.path.insert(0, str(EFFECTS))
import rollout
from effect_data import EffectRenderer, compare_choice, forecast, fingerprint, read_replay, rows
from sts2rl.greedy import equivalence_classes, merged_argmax
from transformers import AutoTokenizer

RNG_SEED = 721063
BATTLE_QUOTA = 10240
MACRO_QUOTA = 4096
TRAIN_MIN = {"attack": 1200, "defense": 1500, "energy": 1500, "draw": 450,
             "positive_synergy": 350, "negative_synergy": 250}
SIG = ("g", "c", "hand", "pl", "en", "orb")
DRAW = re.compile(r"\bdraw (\d+) cards?\b", re.I)
CHARGE = re.compile(r"\bchannel \d+ (?:Lightning|Frost|Dark|Plasma|Glass)\b", re.I)
RANDOM = re.compile(r"\brandom\b|choose [0-9]+ of", re.I)
CAMPAIGN = ("Q4V", "Q4X")


@dataclass
class Case:
    seed: str
    step: int
    raw: dict
    history: list
    teacher: int
    source: str


@dataclass
class Branch:
    case: Case
    first: int
    before: object
    obs: object
    actions: list = field(default_factory=list)
    first_result: dict | None = None
    hidden: bool = False
    last: dict | None = None
    visible_plan: list = field(default_factory=list)


def frame(obs, action=0):
    return rollout.describe(obs, action, np.zeros(obs.num_actions))


def seed_pool(excluded):
    selected = defaultdict(set)
    for row in rows(EFFECTS / "train.jsonl.gz"):
        if row["phase"] == "combat" and row["seed"] not in excluded:
            selected[row["seed"]].add(int(row["id"].rsplit(":", 1)[-1]))
    cases = []
    for seed, wanted in sorted(selected.items()):
        student = seed.startswith("Q4P")
        if student:
            records = rows(OPD / "on_policy" / f"{seed}.jsonl.gz")
            header, *replay = records
            indexed = {r["step"]: r for r in replay}
            history = header["actions"]
        else:
            replay = read_replay(seed)
            indexed = replay
            history = [r["executed"] for r in replay]
        for step in sorted(wanted):
            raw = indexed[step]
            if raw["d"] == 1 and 2 <= len(raw["c"]) <= 52 and not seed.startswith(CAMPAIGN):
                cases.append(Case(seed, step, raw, history, raw["a"], "on_policy" if student else "teacher"))
    rng = random.Random(RNG_SEED)
    rng.shuffle(cases)
    priority = [c for c in cases if c.source == "on_policy"]
    rest = [c for c in cases if c.source != "on_policy"]
    # Interleave dangerous positions with ordinary play; retain all on-policy disagreements first.
    dangerous = sorted((c for c in rest if forecast(c.raw) >= c.raw["g"][2]),
                       key=lambda c: max(0, c.raw["g"][2] - forecast(c.raw)))
    ordinary = [c for c in rest if forecast(c.raw) < c.raw["g"][2]]
    return priority + dangerous + ordinary


def card_values(raw, move):
    _, source, *_ = move
    if not source or source[0] != 4:
        return (0, 0, 0)
    for cid, up, cost, _, damage, block in raw["hand"]:
        if (cid, up) == (source[1], source[3]):
            return cost, damage, block
    return (0, 0, 0)


def alternatives(case, renderer):
    raw, gold = case.raw, case.teacher
    moves = raw["c"]
    eq = raw.get("eq")
    valid = [i for i, move in enumerate(moves) if i != gold and move != moves[gold]
             and (not eq or eq[i] != eq[gold])]
    if not valid:
        return []
    played = raw.get("executed", gold)
    block = [i for i in valid if moves[i][0] == 2 and card_values(raw, moves[i])[2] > 0]
    damage = [i for i in valid if moves[i][0] == 2 and card_values(raw, moves[i])[1] > 0]
    draws = [i for i in valid if moves[i][0] == 2 and DRAW.search(renderer.action_evidence(raw, moves[i]) or "")]
    pair = (played if case.source == "on_policy" and played in valid else
            max(block, key=lambda i: card_values(raw,moves[i])[2]) if forecast(raw) > 0 and block else
            draws[0] if draws else max(damage, key=lambda i: card_values(raw,moves[i])[1]) if damage else
            compare_choice(raw, gold))
    return [gold, pair] if pair is not None and pair in valid else []


def same_turn(branch):
    return (not branch.obs.done and not branch.obs.stuck and branch.obs.in_combat
            and branch.obs.floor == branch.before.floor
            and branch.obs.combats_won == branch.before.combats_won
            and branch.last["g"][7] == branch.case.raw["g"][7])


def new_cards(raw, following):
    previous = Counter((c[0], c[1]) for c in raw["hand"])
    return sum((Counter((c[0], c[1]) for c in following["hand"]) - previous).values())


def run_branches(engine, teacher, config, renderer, cases):
    pairs = [(case, alternatives(case, renderer)) for case in cases]
    assignments = [(case, move) for case, moves in pairs for move in moves]
    frames = engine.reset_some({i: {**rollout.reset_spec(case.seed), "replay": case.history[:case.step]}
                               for i, (case, _) in enumerate(assignments)})
    branches = {}
    for i, (case, move) in enumerate(assignments):
        obs = frames[i]
        actual = frame(obs)
        if any(actual.get(k) != case.raw.get(k) for k in SIG):
            raise ValueError(f"Replay state mismatch for {case.seed}:{case.step}")
        branches[i] = Branch(case, move, obs, obs, last=actual)
    for depth in range(20):
        active = [i for i, b in branches.items() if same_turn(b)]
        if not active:
            break
        moves = [None] * len(engine)
        if depth == 0:
            for i in active:
                moves[i] = branches[i].first
        else:
            multi = [i for i in active if branches[i].obs.num_actions > 1]
            if multi:
                obs = [branches[i].obs for i in multi]
                probabilities = rollout.probabilities(obs, teacher, config, "cuda")
                for i, o, p in zip(multi, obs, probabilities):
                    moves[i] = int(merged_argmax(o, p))
            for i in active:
                if branches[i].obs.num_actions == 1:
                    moves[i] = 0
        following = engine.step(moves)
        for i in active:
            branch = branches[i]
            old = branch.last
            move = old["c"][moves[i]]
            rule = renderer.action_evidence(old, move) or ""
            if not branch.hidden:
                branch.visible_plan.append(renderer.base.renderer.option(move, {}))
            branch.actions.append(moves[i])
            branch.obs = following[i]
            branch.last = frame(following[i])
            if depth == 0:
                branch.first_result = branch.last
            if (move[0] == 3 or RANDOM.search(rule) or DRAW.search(rule)
                    or (same_turn(branch) and new_cards(old, branch.last))):
                branch.hidden = True
    output = defaultdict(list)
    for b in branches.values():
        if b.obs.stuck or same_turn(b) or b.first_result is None:
            continue
        output[(b.case.seed, b.case.step)].append(b)
    return [bs for bs in output.values() if len(bs) == 2]


def enemies(raw):
    return {e["s"]: e for e in raw.get("en", ()) if e["al"]}


def attack_intent(raw):
    return sum(e["it"][0] * e["it"][1] for e in enemies(raw).values() if e["it"][2][0])


def draw_notes(raw, renderer):
    draw_count = len(raw.get("drawl", []))
    if not draw_count or raw.get("top"):
        return "", None
    profile = Counter()
    for card, upgrade in raw["drawl"]:
        key = renderer.vocab[card]["key"].partition(".")[-1]
        rule = renderer.base.effect(card, upgrade) or ""
        if re.search(r"\b(?:Unplayable|Curse)\b", rule, re.I) or key in {"ASCENDERS_BANE","GREED","DAZED","WOUND","BURN","VOID"}:
            profile["bad"] += 1
        if re.search(r"\bgain \d+ block\b", rule, re.I):
            profile["block"] += 1
    return (f"Unordered draw pile: {draw_count} cards, {profile['block']} with listed direct Block, "
            f"{profile['bad']} identified curses/unplayable statuses. No hidden order is shown.", (draw_count, profile))


def branch_text(branch, label, renderer, pool):
    raw, first, final = branch.case.raw, branch.first_result, branch.last
    move = raw["c"][branch.first]
    rule = renderer.action_evidence(raw, move) or ""
    details = []
    tags = {"defense"}
    ended_immediately = not first.get("pl") or first["g"][7] != raw["g"][7] or first["g"][1] != raw["g"][1]
    if move[0] == 2:
        cost, damage, block = card_values(raw, move)
        if cost >= 0:
            details.append(f"cost {cost} of {raw['g'][5]} energy")
            tags.add("energy")
    else:
        damage = block = 0
    target = move[2]
    if damage and target and target[0] == 2 and target[2] == 2 and target[3] in enemies(raw):
        enemy = enemies(raw)[target[3]]
        threshold = enemy["hp"] + enemy["b"]
        details.append(f"target slot {target[3]} has {enemy['hp']} HP + {enemy['b']} block; listed {damage} damage vs {threshold} raw lethal threshold")
        tags.add("attack")
        if damage < threshold and forecast(raw) >= raw["g"][2]:
            tags.add("negative_synergy")
    if not ended_immediately:
        details.append(f"immediate block {first['pl']['b']}, energy {first['g'][5]}, projected end-turn HP loss {forecast(first):g}")
        if damage or any(e["hp"] < enemies(raw).get(e["s"], e)["hp"] for e in first.get("en", [])):
            tags.add("attack")
        before, after = attack_intent(raw), attack_intent(first)
        if after > before:
            details.append(f"enemy attack intent rises from {before} to {after}")
            tags.add("negative_synergy")
        if first["g"][5] > max(0, raw["g"][5] - max(0, cost if move[0] == 2 else 0)) and move[0] == 2:
            details.append("observed energy gain changes the follow-up budget")
            tags.add("positive_synergy")
    if CHARGE.search(rule) and raw["orb"] and len(raw["orb"]) == raw["os"]:
        oldest, _, active = raw["orb"][0]
        details.append(f"full slots trigger oldest {renderer.title(oldest)} with evoke value {active} on channel")
        tags.add("positive_synergy")
    draw = DRAW.search(rule)
    if draw and not ended_immediately:
        cards = int(draw[1])
        tags.add("draw")
        available = first["g"][5]
        details.append(f"listed draw {cards} leaves {available} energy for playable hits")
        if pool and cards <= pool[0] and "if " not in rule.lower() and "for each" not in rule.lower():
            n, profile = pool
            k = profile["block"] if forecast(raw) else profile["bad"]
            if 0 < k < n:
                unseen = comb(n-k, cards) if cards <= n-k else 0
                role = "a listed block card" if forecast(raw) else "an identified curse/status"
                details.append(f"with a uniform unknown order, chance to see {role} is {100*(1-unseen/comb(n,cards)):.0f}%")
        if available:
            tags.add("positive_synergy")
        else:
            tags.add("negative_synergy")
    current_hp = raw["g"][2]
    if not branch.hidden:
        remainder = [x for x in branch.visible_plan[1:] if x != "end turn"]
        if remainder:
            details.append("same-turn follow-up " + " → ".join(remainder[:6]))
            if len(remainder) > 6:
                details[-1] += " → further plays"
        if branch.obs.combats_won > branch.before.combats_won:
            details.append("engine branch finishes the fight")
        else:
            details.append(f"observed end-of-turn HP {branch.obs.hp} from {current_hp}")
            if branch.obs.hp <= 0:
                tags.add("negative_synergy")
    else:
        details.append("specific follow-up depends on newly revealed cards or other variable effects")
    return f"{label}: " + "; ".join(details), tags


def pack(pair, renderer, labels, rng):
    case = pair[0].case
    raw = case.raw
    rendered = renderer.render(raw)
    if "attacks" in rendered["state"] and len(rendered["state"]) > 6500:
        return None
    order = list(range(len(raw["c"])))
    rng.shuffle(order)
    index_to_label = {index: labels[i] for i, index in enumerate(order)}
    selected = case.teacher
    target_origin = "teacher"
    if pair[0].obs.hp <= 0 < pair[1].obs.hp:
        # Keep inconsistent examples only when both observed same-turn plans were visible.
        if (pair[0].hidden or pair[1].hidden or len(enemies(raw)) != 1
                or pair[1].obs.combats_won > pair[1].before.combats_won):
            return None
        selected = pair[1].first
        target_origin = "engine_survival"
    draw_context, pool = draw_notes(raw, renderer) if any(
        DRAW.search(renderer.action_evidence(raw, raw["c"][b.first]) or "") for b in pair) else ("", None)
    if draw_context:
        rendered["state"] += "\n" + draw_context
    prompt = rollout.render_prompt({**rendered, "actions": [rendered["actions"][i] for i in order]},
                                   labels[:len(order)], [], "")
    if len(prompt) > 6800:
        return None
    pairs = sorted(pair, key=lambda b: index_to_label[b.first])
    compare = " versus ".join(f"{index_to_label[b.first]} ({rendered['actions'][b.first]})" for b in pairs)
    measured = [branch_text(b, index_to_label[b.first], renderer, pool) for b in pairs]
    facts = (f"{raw['g'][2]} HP, {raw['pl']['b']} block, {raw['g'][5]} energy. "
             f"Enemy attack intent totals {attack_intent(raw)}; ending now projects {forecast(raw):g} HP loss. "
             f"Orb slots {len(raw['orb'])}/{raw['os']}.")
    evidence = f"Situation: {facts}\nCompare: {compare}.\nPayoff: {' | '.join(text for text, _ in measured)}."
    tags = sorted(set.union(*(tags for _, tags in measured)))
    eq = raw.get("eq") or [json.dumps(move) for move in raw["c"]]
    return {"id": f"{case.seed}:{case.step}", "seed": case.seed, "phase": "combat",
            "family": {1:"end_turn",2:"play",3:"potion",4:"discard_potion"}.get(raw["c"][selected][0],"combat"),
            "prompt": prompt, "gold": index_to_label[selected],
            "equivalent": [index_to_label[i] for i in order if eq[i] == eq[selected]], "evidence": evidence,
            "source": case.source, "target_origin": target_origin, "tags": tags,
            "branches": [{"first": b.first, "choices": b.actions, "hidden_followup": b.hidden, "end_hp": b.obs.hp,
                          "won_battle": b.obs.combats_won > b.before.combats_won} for b in pairs]}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()
    started = time.monotonic()
    rollout.configure_cuda()
    torch.set_num_threads(2)
    teacher, config = rollout.load_teacher(rollout.TEACHER)
    teacher.cuda()
    tokenizer = AutoTokenizer.from_pretrained(rollout.PREVIOUS / "model", local_files_only=True)
    labels = list(rollout.label_tokens(tokenizer, rollout.action_labels(tokenizer)))
    game = rollout.game_setup()
    dev = list(rows(ORDER / "dev.jsonl.gz"))
    excluded = {r["seed"] for r in rows(EFFECTS / "dev.jsonl.gz")}
    excluded.update(r["seed"] for r in dev)
    macro = [r for r in rows(ORDER / "train.jsonl.gz") if r["phase"] == "macro" and r["seed"] not in excluded]
    pool = seed_pool(excluded)
    rng = random.Random(RNG_SEED)
    combat = []
    coverage = Counter()
    target = 64 if args.smoke else BATTLE_QUOTA
    width = 24
    seen = {fingerprint(r["prompt"]) for r in rows(EFFECTS / "dev.jsonl.gz")}
    print(json.dumps({"available_combat":len(pool),"available_macro":len(macro),"target":target}), flush=True)
    with rollout.env.VecEnv(width, labels=True) as engine:
        renderer = EffectRenderer(rollout.make_renderer(engine, game), game)
        for start in range(0, len(pool), width//2):
            for pair in run_branches(engine, teacher, config, renderer, pool[start:start+width//2]):
                r = pack(pair, renderer, labels, rng)
                if not r:
                    continue
                key = fingerprint(r["prompt"])
                if key in seen:
                    continue
                if len(tokenizer.encode(r["evidence"], add_special_tokens=False)) > 310:
                    continue
                if len(combat) >= target and not any(coverage[k] < TRAIN_MIN[k] for k in r["tags"]):
                    continue
                seen.add(key)
                combat.append(r)
                coverage.update(r["tags"])
            if start % 240 == 0:
                print(json.dumps({"examined":start+width//2,"accepted":len(combat),"coverage":dict(coverage),
                                  "seconds":round(time.monotonic()-started)}),flush=True)
            if len(combat) >= target and (args.smoke or all(coverage[k] >= v for k,v in TRAIN_MIN.items())):
                break
    if not args.smoke and (len(combat) < target or len(macro) < MACRO_QUOTA or any(coverage[k] < v for k,v in TRAIN_MIN.items())):
        raise RuntimeError(f"Coverage shortfall: combat={len(combat)}, macro={len(macro)}, tags={coverage}")
    data = combat + macro[:(32 if args.smoke else MACRO_QUOTA)]
    assert not {r["seed"] for r in data} & excluded
    rng.shuffle(data)
    out = WORK / ("smoke" if args.smoke else "data")
    out.mkdir(exist_ok=True)
    rollout.save_jsonl(out/"train.jsonl.gz",data)
    rollout.save_jsonl(out/"dev.jsonl.gz",dev)
    report = {"train":len(data),"combat":len(combat),"macro":len(data)-len(combat),"dev":len(dev),
              "coverage":dict(coverage),"label_origin":dict(Counter(r["target_origin"] for r in combat)),
              "source":dict(Counter(r["source"] for r in combat))}
    (out/"manifest.json").write_text(json.dumps(report,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(report),flush=True)


if __name__ == "__main__":
    main()
