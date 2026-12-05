"""Build pre-decision evidence without looking at the teacher action or a future state."""
import gzip
import hashlib
import json
import random
import re
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent / "defect_qwen4b_effects_20261130"
OLD = HERE.parent / "defect_qwen4b_lora_20261130_20k"
SEED = 614023


def rows(path):
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        yield from map(json.loads, handle)


def write_rows(name, data):
    target = HERE / name
    with gzip.open(target.with_suffix(".tmp"), "wt", encoding="utf-8") as handle:
        for row in data:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    target.with_suffix(".tmp").replace(target)


def clean_name(s):
    return re.sub(r"\s*\+(\d+)", r" +\1", s).strip()


def parts(prompt):
    body, moves = prompt.split("\n\nLegal moves:\n")
    state, _, rules = body.partition("\n\nRelevant rules and card effects:\n")
    ruleset = {}
    for line in rules.splitlines():
        name, sep, rule = line.partition(": ")
        if sep and "[" not in rule and not re.search(r"<(?!InCombat>)[^>]*>|[{}]", rule):
            ruleset[clean_name(name.split(" [")[0])] = rule.replace("<InCombat>", "").strip()
    return state, ruleset, dict(line.split(": ", 1) for line in moves.splitlines())


def combat_facts(state, rules, moves):
    resources = re.search(r"^HP (\d+)/(\d+); block (\d+); energy (\d+)/", state, re.M)
    forecast = re.search(r"End turn forecast: [^\n]*?HP loss ([\d.]+)", state)
    handline = re.search(r"^Hand: (.*)$", state, re.M)
    if not (resources and forecast and handline):
        return None
    hp, _, block, energy = map(int, resources.groups())
    loss = float(forecast[1].rstrip("."))
    situation = f"{hp} HP, {block} block and {energy} energy. Ending now projects {loss:g} HP loss."
    enemies = {int(i): (int(h), int(b)) for i, h, b in re.findall(
        r"^Enemy (\d+) [^\n]*?: HP (\d+)/\d+, block (\d+)", state, re.M)}
    hand = {}
    for item in handline[1].split("; "):
        m = re.fullmatch(r"(.+) \(cost (\d+)(?:, [^)]*)?\)", item)
        if m:
            hand.setdefault(clean_name(m[1]), set()).add(int(m[2]))
    orb = re.search(r"Orbs (\d+)/(\d+)", state)
    evoke = re.search(r"The next channel evokes oldest (.+?), then removes its passive", state)
    if orb and int(orb[2]) > 0:
        oldest = re.search(r"oldest first\): ([^(\n;]+) \(", state)
        situation += f" Orb slots occupied: {orb[1]}/{orb[2]}"
        situation += (f", oldest {oldest[1]}." if oldest else ".")
    candidates = []
    for move in moves:
        if move == "end turn":
            candidates.append((move, f"ending accepts the current {loss:g} HP-loss forecast", "end"))
            continue
        if not move.startswith("play "):
            continue
        name = clean_name(move[5:].split(" target:")[0])
        rule = rules.get(name, "")
        costs = hand.get(name, set())
        if len(costs) != 1 or not rule or len(rule) > 165:
            continue
        left = energy - next(iter(costs))
        if left < 0:
            continue
        draw = re.search(r"(?:^|\. )Draw (\d+) cards?\.", rule, re.I)
        channel = re.search(r"(?:^|\. )Channel (\d+) (Lightning|Frost|Dark|Plasma)\.", rule)
        block_card = re.search(r"(?:^|\. )Gain (\d+) Block\.", rule)
        if channel and orb and int(orb[2]) > 0:
            slots = int(orb[2]) - int(orb[1])
            if slots == 0 and evoke:
                impact = f"the first channel immediately evokes {evoke[1]}"
            elif slots >= int(channel[1]):
                impact = f"{slots} open slots absorb the channel without an immediate evoke"
            else:
                continue
            if draw:
                impact += f"; the draw can find a follow-up with {left} energy after payment, before other effects"
            tag = "orb"
        elif draw:
            impact = f"the draw can find a follow-up with {left} energy after payment, before other effects; its identity is unknown"
            tag = "draw"
        elif block_card:
            margin = min(loss, int(block_card[1]))
            impact = (f"with unchanged incoming damage, up to {margin:g} of that block would cover the forecast HP loss; "
                      f"the energy budget after payment is {left} before other effects")
            tag = "block"
        elif re.search(r"(?:^|\. )Deal \d+ damage\b", rule, re.I):
            slot = re.search(r"target: .+ slot (\d+)$", move)
            if not slot or int(slot[1]) not in enemies:
                continue
            target_hp, target_block = enemies[int(slot[1])]
            impact = (f"compare the damage with {target_hp} HP plus {target_block} block before target modifiers; "
                      f"the energy budget after payment is {left} before other effects")
            tag = "damage"
        else:
            continue
        candidates.append((move, f"{rule} {impact[0].upper() + impact[1:]}", tag))
    return situation, candidates


def macro_facts(state, rules, moves):
    resources = re.search(r"HP (\d+)/(\d+), gold (\d+)", state)
    roles = re.search(r"direct damage (\d+), direct block (\d+), draw (\d+), energy (\d+)", state)
    if not resources or not roles:
        return None
    hp, maximum, gold = map(int, resources.groups())
    damage, block, draw, energy = roles.groups()
    situation = (f"{hp}/{maximum} HP and {gold} gold. Visible deck sources: "
                 f"{damage} direct damage, {block} direct block, {draw} draw, {energy} energy.")
    candidates = []
    for move in moves:
        purchase = re.fullmatch(r"buy (.+) price (\d+)", move)
        reward = re.fullmatch(r"take card reward (.+)", move)
        route = re.search(r"rest in (-?\d+), shop in (-?\d+), minimum elites (\d+), minimum fights (\d+)", move)
        if route:
            rest, shop, elites, fights = route.groups()
            rest_text = f"rest distance {rest}" if rest != "-1" else "no reachable rest shown"
            shop_text = f"shop distance {shop}" if shop != "-1" else "no reachable shop shown"
            detail = f"{rest_text}, {shop_text}, at least {elites} elites and {fights} fights; healing or shopping depends on the chosen route"
            candidates.append((move.split(" boss in")[0], detail, "route"))
        elif " | Outcome: " in move:
            name, outcome = move.split(" | Outcome: ", 1)
            if len(outcome) <= 185 and not re.search(r"[<>{}]", outcome):
                candidates.append((name, outcome, "event"))
        elif move in ("card reward alternative Skip", "leave or skip"):
            detail = "keep the current draw cycle" if move.startswith("card reward") else f"keep {gold} gold and the current deck"
            candidates.append((move, detail, "pass"))
        elif move in ("rest site choice Smith", "rest site choice Rest"):
            detail = ("upgrade an existing card without adding another draw" if move.endswith("Smith")
                      else f"recover HP before future fights, with {maximum-hp} HP currently missing")
            candidates.append((move, detail, "rest"))
        elif purchase or reward:
            name = clean_name((purchase or reward)[1])
            rule = rules.get(name, "")
            if name == "Card removal service" and purchase:
                detail, tag = "removing a card can increase access to the remaining cards", "remove"
            elif rule and len(rule) <= 140:
                if re.search(r"\bdraw \d", rule, re.I):
                    link, tag = f"extra draws can reach other cards; the deck lists {energy} energy sources to support follow-ups", "draw"
                elif re.search(r"\b(?:gain|generate) \d+ energy", rule, re.I):
                    link, tag = f"extra energy can convert cards in hand into plays; the deck lists {draw} draw sources", "energy"
                elif re.search(r"\bFrost\b|gain \d+ Block", rule, re.I):
                    link, tag = f"can support defense alongside {block} direct block sources", "block"
                elif re.search(r"\bLightning\b|deal \d+ damage", rule, re.I):
                    link, tag = f"can support offense alongside {damage} direct damage sources", "damage"
                else:
                    continue
                detail = f"{rule} This {link}" if link.startswith("can ") else f"{rule} {link[0].upper() + link[1:]}"
            else:
                continue
            if purchase:
                detail += f"; spending {purchase[2]} leaves {gold-int(purchase[2])} gold"
            candidates.append((move, detail, tag))
    return situation, candidates


def evidence(prompt, phase):
    state, rules, legal = parts(prompt)
    # No gold, previous rationale, hidden branch, seed outcome, or candidate label is used.
    result = (combat_facts if phase == "combat" else macro_facts)(state, rules, set(legal.values()))
    if not result:
        return None
    situation, candidates = result
    # Stable, label-independent tie-breaker. Compare distinct mechanisms where possible.
    rank = lambda c: hashlib.sha256((state + "\n" + c[0]).encode()).digest()
    candidates.sort(key=rank)
    if len({c[0] for c in candidates}) < 2:
        return None
    first = next((c for c in candidates if c[2] in ("orb", "draw", "energy")), candidates[0])
    others = [c for c in candidates if c[0] != first[0]]
    preferred = ("block" if re.search(r"projects (?!0 HP)[\d.]+ HP loss", situation) else "damage")
    second = next((c for c in others if c[2] == preferred and c[2] != first[2]), None)
    second = second or next((c for c in others if c[2] != first[2]), others[0])
    pair = sorted([first, second], key=rank)
    return (f"Situation: {situation}\nCompare: {pair[0][0]} versus {pair[1][0]}.\n"
            f"Payoff: {pair[0][0]}: {pair[0][1]}. {pair[1][0]}: {pair[1][1]}.")


def teacher_in_pair(row, ref):
    if not ref:
        return False
    options = parts(row["prompt"])[2]
    pair = ref.splitlines()[1].removeprefix("Compare: ").removesuffix(".").split(" versus ")
    return any(options[k].split(" | Outcome: ")[0].split(" boss in")[0] in pair for k in row["equivalent"])


def build():
    originals = {split: list(rows(SOURCE / f"{split}.jsonl.gz")) for split in ("train", "dev")}
    training_seeds = {r["seed"] for r in originals["train"]}
    training_seeds.update(r["seed"] for r in rows(OLD / "sft_data/train.jsonl.gz"))
    assert training_seeds.isdisjoint(r["seed"] for r in originals["dev"])
    report = {}
    for split, records in originals.items():
        random.Random(SEED).shuffle(records)
        selected = []
        for phase in ("combat", "macro"):
            quota = 4096 if split == "train" else 128
            phase_rows = []
            for r in records:
                if r["phase"] != phase:
                    continue
                ref = evidence(r["prompt"], phase)
                # Select only AFTER the pair, its order and its evidence have been fixed.
                # This avoids training on justifications for two moves and answering with an unrelated third.
                if split == "train" and not teacher_in_pair(r, ref):
                    continue
                # Keep the held-out set unconditional, including unsupported evidence cases.
                phase_rows.append({**{k: r[k] for k in ("id","seed","prompt","gold","equivalent","phase","family")},
                                   "evidence": ref})
                if len(phase_rows) == quota:
                    break
            if len(phase_rows) != quota:
                raise ValueError(f"{split} {phase}: only {len(phase_rows)} usable rows")
            selected.extend(phase_rows)
        random.Random(SEED + 1).shuffle(selected)
        assert len({r["id"] for r in selected}) == len(selected)
        write_rows(f"{split}.jsonl.gz", selected)
        report[split] = {"n": len(selected), "seeds": len({r["seed"] for r in selected}),
                         "families": dict(Counter(r["family"] for r in selected)),
                         "with_evidence": sum(bool(r["evidence"]) for r in selected),
                         "teacher_in_pair": sum(teacher_in_pair(r, r["evidence"]) for r in selected)}
    (HERE / "data_report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    build()
