"""Generate Chinese explanations from two independently replayed engine branches."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import random
import sys

import numpy as np


WORK = Path(__file__).resolve().parent
ROOT = WORK.parent
sys.path.insert(0, str(ROOT / "game-v0.111.0/python"))
from sts2env import env
from sts2rl.replay import describe


FAMILIES = ("survival", "target", "vulnerable", "orbs", "energy")
LANGUAGE_TESTS = [
    {"id": "notice", "prompt": "把这两句合并成一句中文通知，保留星期、时间和地点，只输出通知。周五14:00开组会。组会在三楼会议室。"},
    {"id": "translation", "prompt": "把这句话翻成中文，只输出译文。The red folder is on the second shelf."},
    {"id": "arithmetic", "prompt": "我有35枚金币，买了3件物品，每件7枚金币。还剩多少枚？只用一句中文回答。"},
]
SURVIVAL_FIELDS = ("对敌伤害", "我方所受伤害", "我方剩余生命")
ENEMY_HP_FIELDS = ("敌人剩余生命",)


class Skip(Exception):
    """The engine state falls outside the task's stated assumptions."""


def need(condition):
    if not condition:
        raise Skip()


def frame_data(frame):
    return describe(frame, 0, np.zeros(frame.num_actions, dtype=np.float32))


def play_index(view, card, slot=None):
    return next((i for i, c in enumerate(view["c"]) if c[0] == 2 and c[1][1] == card
                 and (slot is None or (c[2] and c[2][3] == slot))), None)


def card_in_hand(view, card):
    row = next((c for c in view["hand"] if c[0] == card), None)
    need(row is not None)
    return row


def living(view):
    return [e for e in view.get("en", []) if e["al"]]


def hp_at(view, slot):
    return next((e["hp"] for e in living(view) if e["s"] == slot), 0)


def combat_view(frame):
    need(frame.in_combat and not frame.done and not frame.stuck)
    return frame_data(frame)


def reset(engine, spec):
    return combat_view(engine.reset_combat(spec))


def play(engine, view, card, slot=None):
    index = play_index(view, card, slot)
    need(index is not None)
    return combat_view(engine.step(index))


def end_turn(engine, view):
    index = next((i for i, c in enumerate(view["c"]) if c[0] == 1), None)
    need(index is not None)
    result = engine.step(index)
    need(not result.stuck and not result.victory)
    return result.hp, not result.done


def make_case(seed, family, character, note, objective, plan_description, observed, ranks, fields, principle, rng,
              proof, holdout=False, preserve_order=False):
    # Choice labels are independent of the card types and of the measured winner.
    order = [0, 1]
    if not preserve_order:
        rng.shuffle(order)
    plans = dict(zip("AB", [plan_description[i] for i in order]))
    scores = dict(zip("AB", [ranks[i] for i in order]))
    facts = dict(zip("AB", [observed[i] for i in order]))
    winner = "平手" if scores["A"] == scores["B"] else max(scores, key=scores.get)
    role = "故障机器人" if character == "DEFECT" else "铁甲战士"
    openings = (f"杀戮尖塔2。角色：{role}。", f"下面是{role}的一次战斗决策。", f"你正在用{role}战斗。")
    prompt = (f"{rng.choice(openings)}{note}\n方案A：{plans['A']}\n方案B：{plans['B']}\n"
              f"目标：{objective}\n请分别列出方案A和B的{ '、'.join(fields) }，"
              "再用「答案：A」「答案：B」或「答案：平手」作答。")
    lines = [principle]
    for token, values in facts.items():
        metrics = "，".join(f"{field}{value}" for field, value in zip(fields, values))
        lines.append(f"方案{token}：{metrics}。")
    lines.append("按题目目标，两方案平手。" if winner == "平手" else f"按题目目标，选择方案{winner}。")
    answer = "答案：" + winner
    return {"id": seed, "family": family, "character": character, "holdout_numbers": holdout, "prompt": prompt,
            "fields": fields, "facts": facts, "answer": winner,
            "completion": "<think>\n" + "\n".join(lines) + "\n</think>\n\n" + answer,
            "engine": proof}


class Builder:
    def __init__(self, engine, names):
        self.engine = engine
        self.vocab = engine.vocab()
        self.id = {key: i for i, key in enumerate(self.vocab)}
        self.names = names

    def enemy_name(self, enemy):
        key = self.vocab[enemy["n"]].removeprefix("MONSTER.")
        return self.names.get(key + ".name", key)

    def opponents(self, view):
        return "、".join(f"{self.enemy_name(e)}（{e['hp']}生命，{e['b']}格挡）" for e in living(view))

    def spec(self, seed, character, deck, index, **extra):
        return {"seed": seed, "character": character, "ascension": 10, "encounter": ("weak", "regular")[index % 2],
                "hp": 68, "max_hp": 75,
                "deck": [{"id": name, "upgrades": upgrade} for name, upgrade in deck], **extra}

    def survival(self, seed, character, index, rng, numeric, fixed_hp=None):
        strike_key, defend_key = f"STRIKE_{character}", f"DEFEND_{character}"
        strike, defend = (self.id["CARD." + name] for name in (strike_key, defend_key))
        if fixed_hp is None:
            deck = [(strike_key, (index // 2) % 2), (defend_key, (index // 4) % 2),
                    (strike_key, 0), (defend_key, 0), (strike_key, 0)]
            spec = self.spec(seed, character, deck, index)
        else:
            spec = {"seed": "QP0001", "character": "DEFECT", "ascension": 10, "encounter": "regular", "hp": 68}
        view = reset(self.engine, spec)
        initial = view["g"][2]
        hits = int(view["pl"]["et"][1])
        need(1 <= hits <= 28 and view["pl"]["b"] == 0)
        need((hits in {13, 16}) == numeric)
        targets = [e for e in living(view) if e["b"] == 0 and e["hp"] > 13 and play_index(view, strike, e["s"]) is not None]
        need(targets)
        target = max(targets, key=lambda e: (e["it"][0] * e["it"][1], e["hp"]))
        slot = target["s"]
        p0, b0 = card_in_hand(view, strike), card_in_hand(view, defend)
        block = b0[5]
        need(block > 0)
        if fixed_hp is None:
            hp = (rng.randint(max(1, hits - block + 1), hits) if (index // 8) % 2 == 0
                  else hits + rng.randint(1, 7))
        else:
            hp = fixed_hp
        # Replay at a safe HP first to measure damage before overkill clamping.
        observed, ranks = [], []
        checks = []
        for card, target_slot in ((strike, slot), (defend, None)):
            before = reset(self.engine, spec)
            branch = play(self.engine, before, card, target_slot)
            direct = target["hp"] - hp_at(branch, slot)
            high_hp, alive = end_turn(self.engine, branch)
            amount = initial - high_hp
            need(alive and amount == (hits if card == strike else max(0, hits - block)))
            before = reset(self.engine, {**spec, "hp": hp})
            need(before["g"][2] == hp and hp_at(before, slot) == target["hp"])
            branch = play(self.engine, before, card, target_slot)
            need(target["hp"] - hp_at(branch, slot) == direct)
            final_hp, st = end_turn(self.engine, branch)
            need(final_hp == max(0, hp - amount) and st == (final_hp > 0))
            observed.append([direct, amount, final_hp])
            checks.append(st)
            ranks.append((int(st), direct))
        need(observed[0][0] == p0[4] and observed[1][0] == 0)
        if fixed_hp is not None:
            need((hits, block, observed[0][0], target["hp"]) == (13, 5, 6, 48))
        prefer_hp = fixed_hp is None and (index // 16) % 5 == 4 and all(checks)
        if prefer_hp:
            ranks = [(int(checks[i]), observed[i][2]) for i in range(2)]
        objective = ("必须先存活，两种都存活时尽量多保留生命。" if prefer_hp
                     else "必须先存活，两种都存活时优先对敌直接伤害更多的方案。")
        note = f"自身生命{hp}、格挡0、能量{view['g'][5]}。敌方合计会攻击{hits}点。目标：{self.enemy_name(target)}，生命{target['hp']}、格挡0。"
        plans = [f"打击目标（耗{p0[2]}能量，对敌造成{observed[0][0]}点伤害），然后结束回合。",
                 f"防御（耗{b0[2]}能量，获得{block}点格挡），然后结束回合。"]
        return make_case(seed, "survival", character, note, objective, plans, observed, ranks, SURVIVAL_FIELDS,
                         "攻击造成的伤害记在敌人身上。格挡先抵消攻击，剩余伤害由自己的生命承受。生命降到0会死亡。",
                         rng, {"spec": {**spec, "hp": hp}, "incoming": hits, "target_slot": slot, "survives": checks},
                         holdout=numeric, preserve_order=fixed_hp is not None)

    def target(self, seed, character, index, rng):
        strike_key = f"STRIKE_{character}"
        strike = self.id["CARD." + strike_key]
        defend = f"DEFEND_{character}"
        upgrade = (index // 2) % 2
        spec = self.spec(seed, character, [(strike_key, upgrade)] * 3 + [(defend, 0)] * 2, index)
        view = reset(self.engine, spec)
        monsters = [e for e in living(view) if play_index(view, strike, e["s"]) is not None]
        need(len(monsters) >= 2)
        attack = card_in_hand(view, strike)[4]
        need(attack > 0)
        prelude_slot, pre_hits = None, 0
        if (index // 4) % 3:
            preparable = [e for e in monsters if not e["b"] and not e["p"] and attack < e["hp"] <= 3 * attack]
            need(preparable)
            low = min(preparable, key=lambda e: e["hp"])
            prelude_slot, pre_hits = low["s"], (low["hp"] - 1) // attack

        def enter():
            row = reset(self.engine, spec)
            for _ in range(pre_hits):
                row = play(self.engine, row, strike, prelude_slot)
            return row

        view = enter()
        monsters = [e for e in living(view) if play_index(view, strike, e["s"]) is not None]
        need(len(monsters) >= 2)
        if pre_hits:
            left = next((e for e in monsters if e["s"] == prelude_slot), None)
            right = max(monsters, key=lambda e: e["hp"])
            need(left is not None and left["hp"] <= attack < right["hp"])
        else:
            left, right = rng.sample(monsters, 2)
        observed, ranks, plans = [], [], []
        for e in (left, right):
            outcome = play(self.engine, enter(), strike, e["s"])
            remaining = hp_at(outcome, e["s"])
            damage = e["hp"] - remaining
            need(remaining == max(0, e["hp"] - max(0, attack - e["b"])))
            observed.append([damage, remaining, int(remaining == 0)])
            ranks.append((remaining == 0, damage))
            plans.append(f"用打击攻击位置{e['s']}的{self.enemy_name(e)}（目标生命{e['hp']}、格挡{e['b']}）。")
        note = f"手里可以打出一张打击，牌面伤害{attack}。当前敌人：{self.opponents(view)}。"
        return make_case(seed, "target", character, note,
                         "只打这一张牌。优先击倒一个目标，击倒情况相同时选实际扣除目标生命更多的方案，仍相同则平手。",
                         plans, observed, ranks, ("目标扣除生命", "目标剩余生命", "击倒"),
                         "伤害先抵消目标的格挡。只有剩余的伤害才扣目标生命。击倒用1表示，未击倒用0表示。",
                         rng, {"spec": spec, "target_slots": [left["s"], right["s"]],
                               "prelude_slot": prelude_slot, "prelude_hits": pre_hits})

    def vulnerable(self, seed, character, index, rng):
        need(character == "DEFECT")
        beam, strike = (self.id["CARD." + key] for key in ("BEAM_CELL", "STRIKE_DEFECT"))
        beam_upgrade = (index // 2) % 2
        active = bool((index // 8) % 2)
        deck = [("BEAM_CELL", beam_upgrade), ("STRIKE_DEFECT", (index // 4) % 2),
                ("DEFEND_DEFECT", 0), ("ZAP", 0), ("BEAM_CELL", beam_upgrade)]
        spec = self.spec(seed, character, deck, index)
        view = reset(self.engine, spec)
        arc, hit = card_in_hand(view, beam)[4], card_in_hand(view, strike)[4]
        targets = [e for e in living(view) if not e["b"] and not e["p"] and e["hp"] > 3 * arc + 2 * hit
                   and play_index(view, beam, e["s"]) is not None and play_index(view, strike, e["s"]) is not None]
        need(targets)
        target = rng.choice(targets)
        def enter():
            view = reset(self.engine, spec)
            return play(self.engine, view, beam, target["s"]) if active else view

        hp = hp_at(enter(), target["s"])
        observed = []
        for first, second in ((beam, strike), (strike, beam)):
            left = play(self.engine, enter(), first, target["s"])
            final = play(self.engine, left, second, target["s"])
            observed.append([hp_at(final, target["s"])])
        expected = [[hp - (arc * 3 // 2) - (hit * 3 // 2)]] * 2 if active else [[hp - arc - hit * 3 // 2], [hp - arc - hit]]
        need(observed == expected)
        status = "已有易伤" if active else "没有易伤"
        note = (f"{self.enemy_name(target)}有{hp}点生命、无格挡、{status}。手里有光束射线和打击，能量足够。"
                f"光束射线先打{arc}点基础伤害，再施加易伤。打击基础伤害{hit}点。易伤使攻击伤害乘1.5并向下取整，叠加只延长时间。")
        plans = ["对同一目标先打光束射线，再打打击。", "对同一目标先打打击，再打光束射线。"]
        return make_case(seed, "vulnerable", character, note, "只算打完两张牌的即时伤害，选择让敌人剩余生命更少的顺序。",
                         plans, observed, [-row[0] for row in observed], ENEMY_HP_FIELDS,
                         "易伤只影响施加后的攻击。先造成的伤害不受后来易伤的影响。", rng,
                         {"spec": spec, "target_slot": target["s"], "prelude_applied_vulnerable": active})

    def orbs(self, seed, character, index, rng):
        need(character == "DEFECT")
        focus, cold, zap = (self.id["CARD." + key] for key in ("DEFRAGMENT", "COOLHEADED", "ZAP"))
        upgrade = (index // 4) % 2
        deck = [("DEFRAGMENT", upgrade), ("COOLHEADED", 0), ("DEFEND_DEFECT", 0), ("ZAP", 1), ("ZAP", 1)]
        full = (index // 2) % 2 == 0
        spec = self.spec(seed, character, deck, index, relics=[] if full else ["RUNIC_CAPACITOR"])

        def start():
            return play(self.engine, play(self.engine, reset(self.engine, spec), zap), zap)

        view = start()
        target = living(view)
        need(len(target) == 1 and target[0]["b"] == 0 and len(view["orb"]) == 3)
        target = target[0]
        evoke = view["orb"][0][2]
        need(evoke > 0 and target["hp"] > evoke + 2 and ((view["os"] == 3) == full))
        observed = []
        for first, second in ((focus, cold), (cold, focus)):
            final = play(self.engine, play(self.engine, start(), first), second)
            observed.append([hp_at(final, target["s"])])
        expected = [[target["hp"] - evoke - (1 + upgrade)], [target["hp"] - evoke]] if full else [[target["hp"]]] * 2
        need(observed == expected)
        note = (f"当前有{view['os']}个球位，放了3个闪电球。唯一敌人是{self.enemy_name(target)}，"
                f"生命{target['hp']}、格挡0。最早球被激发会打{evoke}点，每点集中让该伤害加1。"
                "有空位时新球只占位，满位时新球会激发最早球。"
                f"碎片整理给予{1+upgrade}集中，冷静头脑生成一个冰霜球，能量足够打出两张。")
        return make_case(seed, "orbs", character, note, "只比较打完两张牌、结束回合前的即时伤害。相同时答平手。",
                         ["先碎片整理，再冷静头脑。", "先冷静头脑，再碎片整理。"], observed,
                         [-row[0] for row in observed], ENEMY_HP_FIELDS,
                         "生成球时看球位是否已满。发生即时激发时，只使用当时已经获得的集中。",
                         rng, {"spec": spec, "prelude": ["ZAP+", "ZAP+"]})

    def energy(self, seed, character, index, rng):
        need(character == "DEFECT")
        finisher_key = ("SUNDER", "GLACIER", "BALL_LIGHTNING", "COLD_SNAP")[(index // 2) % 4]
        final_card = self.id["CARD." + finisher_key]
        turbo, defend = (self.id["CARD." + key] for key in ("TURBO", "DEFEND_DEFECT"))
        upgrade = (index // 8) % 2
        pre_spent = (index // 16) % 3
        deck = [("TURBO", upgrade), (finisher_key, 0), ("DEFEND_DEFECT", 0),
                ("DEFEND_DEFECT", 0), ("DEFEND_DEFECT", 0)]
        spec = self.spec(seed, character, deck, index)

        def start():
            view = reset(self.engine, spec)
            for _ in range(pre_spent):
                view = play(self.engine, view, defend)
            return view

        view = start()
        energy = view["g"][5]
        need(energy > 0 and living(view))
        card_names = {"SUNDER": "分离", "GLACIER": "冰川", "BALL_LIGHTNING": "球状闪电", "COLD_SNAP": "寒流"}
        c = card_names[finisher_key]
        cost = card_in_hand(view, final_card)[2]
        need(cost >= 0)
        results = []
        for card in (turbo, defend):
            ready = play(self.engine, start(), card)
            after, final_cost = ready["g"][5], card_in_hand(ready, final_card)[2]
            index_to_play = play_index(ready, final_card)
            playable = index_to_play is not None
            need(final_cost == cost and playable == (after >= final_cost))
            if playable:
                check = self.engine.step(index_to_play)
                need(not check.stuck)
            results.append([after, int(playable)])
        gain = results[0][0] - energy
        need(gain in (2, 3) and results[1][0] == energy - 1)
        note = (f"当前{energy}能量。手里有0费的内核加速，打出后立刻增加{gain}能量。"
                f"防御耗1能量。{c}耗{cost}能量，场上有合法目标。当前敌人：{self.opponents(view)}。")
        return make_case(seed, "energy", character, note,
                         f"比较哪个方案可以接着打出{c}。两个都能或都不能时选平手。可打用1表示，不可打用0表示。",
                         [f"先打内核加速，再尝试打{c}。", f"先打防御，再尝试打{c}。"],
                         results, [row[1] for row in results], ("准备后能量", "可打"),
                         "先结算准备动作获得或消耗的能量。准备后能量达到下一张牌的费用才能打出。",
                         rng, {"spec": spec, "prelude_defends": pre_spent, "second_card": finisher_key})


def generate_group(job, names):
    family, role, tag, size, numeric = job
    items = []
    # The prefix includes the split, the role and family. Each real seed is used once per group.
    prefix = f"RS{tag}{FAMILIES.index(family)}"
    seen = set()
    with env.Sts2Env() as engine:
        builder = Builder(engine, names)
        build = getattr(builder, family)
        for index in range(max(300, size * 16)):
            seed = f"{prefix}{index:05d}"
            rng = random.Random(seed)
            try:
                args = (seed, role, index, rng)
                row = build(*args, numeric) if family == "survival" else build(*args)
            except Skip:
                continue
            digest = hashlib.sha256(row["prompt"].encode("utf-8")).digest()
            if digest in seen:
                continue
            seen.add(digest)
            items.append(row)
            if len(items) == size:
                break
    if len(items) < size:
        raise RuntimeError(f"{tag}/{family}: created {len(items)} distinct prompts, wanted {size}")
    print(tag, family, len(items), dict(Counter(x["answer"] for x in items)), flush=True)
    return tag, family, items


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--train-per-family", type=int, default=600)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.output.exists() or min(args.train_per_family, args.workers) < 1:
        parser.error("Use positive limits and a fresh output")
    game = WORK / "game"
    release = json.loads((game / "release_info.json").read_text(encoding="utf-8"))
    if release["version"] != "v0.111.1":
        raise ValueError(f"Unexpected game version {release['version']}")
    os.environ["STS2_GAME_DIR"] = str(game)
    env.DOTNET = ROOT / "dotnet/dotnet"
    names = json.loads((game / "res/localization/zhs/monsters.json").read_text(encoding="utf-8-sig"))
    train_count = 3 if args.smoke else args.train_per_family
    dev_count = 3 if args.smoke else 25
    test_count = 3 if args.smoke else 32
    jobs = [(fam, "DEFECT", tag, count, False) for tag, count in (("TR", train_count), ("DV", dev_count), ("TE", test_count))
            for fam in FAMILIES]
    jobs.extend([("survival", "DEFECT", "NU", test_count, True),
                 ("survival", "IRONCLAD", "IC", test_count, False),
                 ("target", "IRONCLAD", "IC", test_count, False)])
    groups = {tag: [] for tag in ("TR", "DV", "TE", "NU", "IC", "FIXED")}
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for tag, _, rows in pool.map(lambda job: generate_group(job, names), jobs):
            groups[tag].extend(rows)
    with env.Sts2Env() as engine:
        builder = Builder(engine, names)
        for hp in (13, 14):
            row = builder.survival(f"example-{hp}", "DEFECT", hp, random.Random(hp), True, fixed_hp=hp)
            groups["FIXED"].append(row)
    assert groups["FIXED"][0]["facts"] == {"A": [6, 13, 0], "B": [0, 8, 5]}
    assert groups["FIXED"][1]["facts"] == {"A": [6, 13, 1], "B": [0, 8, 6]}
    # Avoid wording-identical rows crossing splits, even when the engine seeds differ.
    prior_prompts = {r["prompt"] for r in groups["TR"]}
    for key in ("DV", "TE", "NU", "IC", "FIXED"):
        groups[key] = [r for r in groups[key] if r["prompt"] not in prior_prompts]
    assert len(groups["FIXED"]) == 2 and all(groups.values())
    manifest = {k: {"rows": len(rows), "families": dict(Counter(r["family"] for r in rows)),
                    "answers": dict(Counter(r["answer"] for r in rows))} for k, rows in groups.items()}
    doc = {"game_version": release["version"], "ascension": 10, "groups": groups,
           "language_tests": LANGUAGE_TESTS, "manifest": manifest}
    with args.output.open("x", encoding="utf-8") as handle:
        json.dump(doc, handle, ensure_ascii=False, separators=(",", ":"))
        handle.write("\n")
    print(json.dumps(manifest), flush=True)


if __name__ == "__main__":
    main()
