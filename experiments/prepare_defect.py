"""Convert AlphaDefect v130051 combat decisions to paired NanoJev records."""

import argparse
from collections import Counter, defaultdict
import gzip
import hashlib
import json
import math
from pathlib import Path
import random


INSTRUCTIONS = "Choose the next legal combat action for the Defect."
INTENTS = ("attack", "buff", "debuff", "defend", "heal/summon", "stun/sleep/escape", "other")
ACTIONS = {1: "end_turn", 2: "play_card", 3: "use_potion", 4: "discard_potion"}
SMOKE = {"train": 800, "dev": 100, "test": 100}
MAIN = {"train": 10_000, "dev": 1_000, "test": 1_000}


def dump(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def write_rows(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n")


def card_name(vocab, card, upgrades):
    return vocab[card]["name"] + (f"+{upgrades}" if upgrades else "")


def render_state(row, vocab):
    act, floor, _, _, _, energy, max_energy, turn, _, _ = row["g"]
    player = row["pl"]

    def powers_text(powers):
        return ", ".join(f"{vocab[i]['name']} {value}" for i, value in powers) or "none"

    lines = [
        f"Defect | act {act+1}, floor {floor}, turn {turn}",
        f"HP {player['hp']}/{player['m']}; block {player['b']}; energy {energy}/{max_energy}",
        f"Powers: {powers_text(player['p'])}",
    ]
    hand = []
    for card, upgrades, cost, playable, damage, block in row["hand"]:
        cost_text = str(cost) if cost >= 0 else ("X" if playable else "unplayable")
        details = [f"cost {cost_text}"]
        if not playable and cost >= 0:
            details.append("unplayable")
        if damage:
            details.append(f"damage {damage}")
        if block:
            details.append(f"block {block}")
        hand.append(f"{card_name(vocab, card, upgrades)} ({', '.join(details)})")
    lines.append("Hand: " + ("; ".join(hand) or "empty"))
    for enemy in row["en"]:
        damage, hits, flags = enemy["it"]
        intent = [label for label, flag in zip(INTENTS, flags) if flag]
        if hits:
            intent.append(f"{damage}x{hits}")
        name = vocab[enemy["n"]]["name"]
        hp, max_hp, block = enemy["hp"], enemy["m"], enemy["b"]
        status = ", ".join(intent) or "none"
        if not enemy["al"]:
            status = "defeated"
        lines.append(f"Enemy {enemy['s']} {name}: HP {hp}/{max_hp}, block {block}, intent {status}; powers {powers_text(enemy['p'])}")
    orbs = "; ".join(f"{vocab[i]['name']} (passive {p}, evoke {e})" for i, p, e in row["orb"])
    lines.append(f"Orbs {len(row['orb'])}/{row['os']} (oldest first): {orbs or 'empty'}")
    lines.append("Potions: " + ("; ".join(f"slot {s} {vocab[i]['name']}" for i, s in row["pot"]) or "none"))
    lines.append("Relics: " + ("; ".join(vocab[i]["name"] + (f" ({c})" if c >= 0 else "") for i, c in row["rel"]) or "none"))
    lines.append(f"Draw {row['draw']}; discard {len(row['disc'])}; exhaust {len(row['exh'])}")
    return "\n".join(lines)


def render_action(option, vocab):
    kind, obj, target, _, _, _, _ = option
    if kind == 1:
        return "End turn"
    if kind == 2:
        assert obj[0] == 4 and obj[2] == 3, option
        action = "Play " + card_name(vocab, obj[1], obj[3])
    elif kind in (3, 4):
        assert obj[0] == 6, option
        action = ("Use " if kind == 3 else "Discard ") + vocab[obj[1]]["name"]
    else:
        raise ValueError(f"Unexpected d=1 combat action: {option}")
    if target is not None:
        assert target[0] == 2, option
        if target[2] == 2:
            action += f" on enemy {target[3]} ({vocab[target[1]]['name']})"
        elif target[2] == 1:
            action += f" on player/ally {target[3]}"
        else:
            raise ValueError(f"Unknown combat target zone: {option}")
    return action


def convert(row, vocab, seed, won, index, split, mass, probabilities):
    keys = [f"a{i}" for i in range(len(row["c"]))]
    criteria = dict(zip(keys, (render_action(c, vocab) for c in row["c"])))
    state_id = f"{seed}-{index:04d}"
    record = {
        "id": state_id, "state_id": state_id, "family_id": "defect-combat-v130051", "split": split,
        "state": render_state(row, vocab),
        "questions": {"action": {"type": "choice", "instructions": INSTRUCTIONS, "criteria": criteria}},
        "gold": {"action": keys[row["a"]]},
        "metadata": {
            "source_group_id": seed, "won": won, "decision_index": index,
            "gold_action_kind": ACTIONS[row["c"][row["a"]][0]],
            "logged_mass": mass, "logged_pr": row["pr"], "raw_candidates": row["c"],
        },
    }
    if mass >= 0.95:
        record["gold_probs"] = {"action": {k: probabilities.get(i, 0.0) / mass for i, k in enumerate(keys)}}
        record["gold_probs_kind"] = {"action": "expert_policy_distribution"}
    return record


def split_seeds(files, random_seed):
    groups = defaultdict(list)
    for path in files:
        with gzip.open(path, "rt", encoding="utf-8") as handle:
            header = json.loads(next(handle))
        seed = header["seed"]
        if header["version"] != 130051 or path.name != f"{seed}.jsonl.gz" or type(header["win"]) is not bool:
            raise ValueError(f"Unexpected replay header in {path}")
        groups[header["win"]].append((path, header["win"]))
    rng = random.Random(random_seed)
    result = defaultdict(list)
    for won in (False, True):
        group = groups[won]
        rng.shuffle(group)
        boundary = round(len(group) * 0.8)
        dev_end = round(len(group) * 0.9)
        for split, subset in (("train", group[:boundary]), ("dev", group[boundary:dev_end]), ("test", group[dev_end:])):
            result[split].extend(subset)
    return result


def scan(splits, vocab, output, random_seed):
    selections, population = {}, {}
    output.mkdir(parents=True, exist_ok=False)
    for split, files in splits.items():
        rng = random.Random(f"{random_seed}/{split}")
        sample, stats = [], Counter()
        low_path = output / "low_test.jsonl"
        low = low_path.open("w", encoding="utf-8", newline="\n") if split == "test" else None
        try:
            for path, won in files:
                seed = path.name.split(".", 1)[0]
                with gzip.open(path, "rt", encoding="utf-8") as handle:
                    next(handle)
                    for index, line in enumerate(handle):
                        row = json.loads(line)
                        if row["d"] != 1 or len(row["c"]) < 2:
                            continue
                        k = len(row["c"])
                        if type(row["a"]) is not int or not 0 <= row["a"] < k:
                            raise ValueError(f"Invalid hard action {seed} decision {index}")
                        pr = dict(row["pr"])
                        if len(pr) != len(row["pr"]) or any(type(i) is not int or not 0 <= i < k or not 0 <= value <= 1 for i, value in pr.items()):
                            raise ValueError(f"Invalid logged distribution {seed} decision {index}")
                        mass = math.fsum(pr.values())
                        stats["multicandidate"] += 1
                        if mass < 0.95:
                            stats["low_mass"] += 1
                            if low is not None:
                                record = convert(row, vocab, seed, won, index, split, mass, pr)
                                low.write(json.dumps(record, separators=(",", ":"), ensure_ascii=False) + "\n")
                            continue
                        stats["high_mass"] += 1
                        capacity = MAIN[split]
                        position = len(sample) if len(sample) < capacity else rng.randrange(stats["high_mass"])
                        if position < capacity:
                            record = convert(row, vocab, seed, won, index, split, mass, pr)
                            if position == len(sample):
                                sample.append(record)
                            else:
                                sample[position] = record
        finally:
            if low is not None:
                low.close()
        if len(sample) != MAIN[split]:
            raise ValueError(f"Insufficient eligible decisions in {split}: {len(sample)}")
        rng.shuffle(sample)
        selections[split], population[split] = sample, dict(stats)
    return selections, population


def training_views(output, name, partition):
    for split, rows in partition.items():
        soft = output / name / "soft" / f"{split}.jsonl"
        hard = output / name / "hard" / f"{split}.jsonl"
        write_rows(soft, rows)
        write_rows(hard, ({**row, "gold_probs": {"action": {k: float(k == row["gold"]["action"])
                    for k in row["questions"]["action"]["criteria"]}},
                    "gold_probs_kind": {"action": "deterministic_truth"}} for row in rows))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path("alpha_replays"))
    parser.add_argument("--out", type=Path, default=Path("data"))
    parser.add_argument("--seed", type=int, default=17)
    args = parser.parse_args()
    vocab = json.loads((args.repo / "data/vocab.json").read_text(encoding="utf-8"))
    files = sorted((args.repo / "evaluations/v130051/replays").glob("*.jsonl.gz"))
    if len(files) != 1_000:
        raise ValueError(f"Expected the complete v130051 evaluation; found {len(files)} replays")
    splits = split_seeds(files, args.seed)
    selected, population = scan(splits, vocab, args.out, args.seed)
    smoke = {s: rows[:SMOKE[s]] for s, rows in selected.items()}
    training_views(args.out, "smoke", smoke)
    training_views(args.out, "main", selected)
    unique_states = {}
    for row in smoke["train"]:
        unique_states.setdefault(row["state"], row)
    overfit = list(unique_states.values())[:32]
    if len(overfit) != 32:
        raise ValueError("Need 32 distinct states for the hard-label overfit test")
    training_views(args.out, "overfit", {"train": overfit, "dev": smoke["dev"][:16], "test": smoke["test"][:16]})
    examples = {}
    for row in selected["train"]:
        m = row["metadata"]
        kind = m["gold_action_kind"]
        if kind not in examples:
            examples[kind] = row
        if kind == "play_card" and m["raw_candidates"][int(row["gold"]["action"][1:])][2] is not None:
            examples.setdefault("targeted_play", row)
        if set(examples) >= {"play_card", "end_turn", "use_potion", "targeted_play"}:
            break
    dump(args.out / "conversion_examples.json", examples)
    dump(args.out / "manifest.json", {
        "split_seed": args.seed, "minimum_logged_mass": 0.95,
        "seeds": {split: {p.name.split(".", 1)[0]: won for p, won in group} for split, group in splits.items()},
        "population": population, "smoke": SMOKE, "main": MAIN, "test_low_count": population["test"]["low_mass"],
        "vocab_sha256": hashlib.sha256((args.repo / "data/vocab.json").read_bytes()).hexdigest(),
    })
    print(json.dumps(population))


if __name__ == "__main__":
    main()
