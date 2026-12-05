"""Render verified observations as Chinese Markdown using the installed game's names."""
from collections import Counter
import gzip
from itertools import groupby
import json
from pathlib import Path
import re

HERE = Path(__file__).resolve().parent
LOCALIZATION = HERE.parent / "game_v01111/res/localization/zhs"
NAMES = {"CARD": ("cards", "title"), "RELIC": ("relics", "title"), "POTION": ("potions", "title"),
         "POWER": ("powers", "title"), "ORB": ("orbs", "title"), "MONSTER": ("monsters", "name"),
         "CHARACTER": ("characters", "title")}
PHASES = ("未知", "战斗", "选择卡牌", "卡牌奖励", "卡包", "奖励", "事件", "休息处", "商店", "宝箱", "水晶球", "路线")
VERBS = ("未知操作", "结束回合", "打出", "使用药水", "丢弃药水", "选择", "确认选择",
         "领取卡牌奖励", "处理卡牌奖励", "选择卡包", "领取奖励", "离开或跳过",
         "选择事件选项", "", "购买", "前往", "拿取宝箱遗物", "跳过宝箱", "挖掘")
PURPOSES = ("变化", "消耗", "移除", "附魔", "丢弃", "升级", "指定效果")
INTENTS = ("攻击", "强化", "施加负面效果", "防御", "治疗或召唤", "晕眩、睡眠或逃跑", "其他")
SPECIAL = {
    "ALT:SKIP": "跳过", "ALT:REROLL": "刷新", "ALT:SACRIFICE": "献祭",
    "MAPNODE:Ancient": "先古之民", "MAPNODE:Boss": "首领战", "MAPNODE:Elite": "精英战",
    "MAPNODE:Monster": "普通战斗", "MAPNODE:RestSite": "休息处", "MAPNODE:Shop": "商店",
    "MAPNODE:Treasure": "宝箱", "MAPNODE:Unknown": "未知房间", "MAPNODE:Unassigned": "未分配节点",
    "REST:HEAL": "休息", "REST:SMITH": "升级", "REST:DIG": "挖掘", "REST:LIFT": "锻炼",
    "SHOP:CARD_REMOVAL": "移除卡牌服务",
    "REWARD:CardReward": "卡牌奖励", "REWARD:GoldReward": "金币", "REWARD:RelicReward": "遗物",
    "REWARD:PotionReward": "药水", "REWARD:CardRemovalReward": "移除卡牌",
    "REWARD:LinkedRewardSet": "组合奖励", "REWARD:SpecialCardReward": "特殊卡牌奖励",
    "CHARACTER.DEFECT": "故障机器人",
    "POWER.FOCUSED_STRIKE_POWER": "集中打击",
    "POWER.SPEED_POTION_POWER": "速度药水",
}
for segment in ("BACK", "FRONT", "MIDDLE"):
    SPECIAL[f"MONSTER.DECIMILLIPEDE_SEGMENT_{segment}"] = "残杀千足虫"


class Chinese:
    def __init__(self, vocab):
        files = {filename for filename, _ in NAMES.values()} | {"events"}
        tables = {name: json.loads((LOCALIZATION / f"{name}.json").read_text(encoding="utf-8-sig"))
                  for name in files}
        self.names = {}
        self.missing = set()
        self.vocab = vocab
        for i, entry in enumerate(vocab):
            key = entry["key"]
            kind, _, identifier = key.partition(".")
            if key in SPECIAL:
                self.names[i] = SPECIAL[key]
            elif kind in NAMES:
                filename, suffix = NAMES[kind]
                if name := tables[filename].get(f"{identifier}.{suffix}"):
                    self.names[i] = name
            elif key.startswith("EVENTOPT:"):
                option = key.split(":", 1)[1]
                table = tables["events"]
                name = table.get(option + ".title")
                event = table.get(option.split(".", 1)[0] + ".title")
                if name:
                    self.names[i] = f"{event} · {name}" if event else name

    def name(self, index):
        if index <= 1:
            return "未知"
        if index not in self.names:
            self.missing.add(self.vocab[index]["key"])
            return self.vocab[index]["name"]
        return re.sub(r"\[/?[a-zA-Z]+\]", "", self.names[index])

    def card(self, index, upgrade):
        return self.name(index) + (f"+{upgrade}" if upgrade else "")

    def entity(self, obj):
        if obj is None:
            return ""
        kind, index, zone, extra = obj
        if kind == 2:
            return f"{self.name(index)}（敌人槽位 {extra}）" if zone == 2 else "自己"
        if kind == 4:
            return self.card(index, extra)
        if kind == 8:
            return f"{self.name(index)}（地图第 {extra[0]} 行、第 {extra[1]} 列）"
        if kind == 9 and isinstance(extra, list):
            amount, relic = extra
            return " ".join(x for x in (self.name(index) if index > 1 else "",
                                        f"{amount}" if amount else "", self.name(relic) if relic else "") if x)
        return self.name(index)

    def action(self, action, english):
        kind, source, target, key, price, second, third = action
        if kind == 18:
            return f"挖掘水晶球格子（坐标 {price}, {second}，工具编号 {third}）"
        name = self.entity(source)
        if target and "{Relic}" in name:
            name = name.replace("{Relic}", f"「{self.entity(target)}」")
            target = None
        text = VERBS[kind] + (f"「{name}」" if name and kind != 15 else name)
        if target and kind != 15:
            target_name = self.entity(target)
            text += f" →「{target_name}」" if kind == 5 else f"（目标「{target_name}」）"
        if key:
            text += f"「{self.name(key)}」"
        if kind == 14:
            text += f"（{price} 金）"
        if kind == 15:
            route = re.search(r"boss in (-?\d+), rest in (-?\d+), shop in (-?\d+), minimum elites (\d+), minimum fights (\d+)", english)
            if route:
                distances = ["未显示可达" if int(d) < 0 else f"{d} 步" for d in route.groups()[:3]]
                text += f"（首领 {distances[0]}，休息处 {distances[1]}，商店 {distances[2]}，至少 {route[4]} 场精英、{route[5]} 场战斗）"
        return text

    def powers(self, powers):
        return "、".join(f"{self.name(index)} {amount}" for index, amount in powers) or "无"

    def state(self, raw):
        _, _, hp, max_hp, gold, energy, max_energy, _, _, _ = raw["g"]
        lines = [f"生命 {hp}/{max_hp}，金币 {gold}"]
        if player := raw.get("pl"):
            lines[0] += f"，格挡 {player['b']}，能量 {energy}/{max_energy}"
            lines.append("玩家能力　" + self.powers(player["p"]))
            hand = []
            for card, upgrade, cost, playable, damage, block in raw["hand"]:
                attributes = [f"费用 {cost if cost >= 0 else 'X'}"] if playable or cost >= 0 else []
                attributes += ["当前不可打出"] if not playable else []
                attributes += [f"伤害 {damage}"] if damage else []
                attributes += [f"格挡 {block}"] if block else []
                hand.append(f"{self.card(card, upgrade)}（{'，'.join(attributes)}）")
            lines.append("手牌　" + ("、".join(hand) or "无"))
            for enemy in raw["en"]:
                damage, hits, flags = enemy["it"]
                intent = [label for label, flag in zip(INTENTS, flags) if flag]
                if hits:
                    intent.append(f"{damage} × {hits}")
                status = ("、".join(intent) or "未显示") if enemy["al"] else "已击败"
                lines.append(f"敌人 {enemy['s']} · {self.name(enemy['n'])}，生命 {enemy['hp']}/{enemy['m']}，"
                             f"格挡 {enemy['b']}，意图 {status}，能力 {self.powers(enemy['p'])}")
            orbs = [f"{self.name(index)}（被动 {passive}，激发 {evoke}）" for index, passive, evoke in raw["orb"]]
            lines.append(f"充能球 {len(orbs)}/{raw['os']}（最早生成的在前）　" + ("、".join(orbs) or "无"))
            lines.append(f"抽牌堆 {raw['draw']} 张，弃牌堆 {len(raw['disc'])} 张，消耗区 {len(raw['exh'])} 张")
            if len(player["et"]) >= 2:
                block, loss = player["et"][:2]
                forecast = f"预计损失 {loss:g} 生命"
                if block > 0:
                    forecast = f"冰霜提供 {block:g} 格挡，{forecast}"
                lines.append(f"立即结束回合预测　{forecast}")
        elif "deck" in raw:
            cards = Counter(map(tuple, raw["deck"]))
            lines.append("牌组　" + "、".join(f"{self.card(*card)} ×{count}" for card, count in cards.items()))
        lines.append("遗物　" + ("、".join(self.name(i) for i, _ in raw["rel"]) or "无"))
        lines.append("药水　" + ("、".join(f"{self.name(i)}（槽位 {s}）" for i, s in raw["pot"]) or "无"))
        if selection := raw.get("sel"):
            purpose, minimum, maximum, count, source = selection
            label = PURPOSES[purpose] if 0 <= purpose < len(PURPOSES) else "其他"
            lines.append(f"选牌用途　{label}，最少 {minimum} 张，最多 {maximum} 张，已选 {count} 张"
                         + (f"，来源「{self.name(source)}」" if source > 1 else ""))
        return lines


def combat_snapshot(row):
    return row["before"]["pl"]["b"], row["before"]["g"][5]


def outcome(row, next_row, zh):
    raw = row["before"]
    after = row["after"]
    _, floor, hp, maximum, gold, _, _, turn, in_combat, _ = raw["g"]
    effects = [f"生命 {hp} → {after['hp']}"]
    if after["floor"] != floor:
        effects.append(f"进入第 {after['floor']} 层")
    if after["battles_won"] > row["battles_won_before"]:
        effects.append("战斗胜利")
    if after["done"]:
        effects.append("对局结束")
    if next_row:
        new = next_row["before"]
        if new["g"][3] != maximum:
            effects.append(f"生命上限 {maximum} → {new['g'][3]}")
        if new["g"][4] != gold:
            effects.append(f"金币 {gold} → {new['g'][4]}")
        if in_combat and new["g"][8] and new["g"][1] == floor:
            block, energy = combat_snapshot(row)
            next_block, next_energy = combat_snapshot(next_row)
            if new["g"][7] != turn:
                effects.append(f"进入第 {new['g'][7]} 回合")
            else:
                if block != next_block:
                    effects.append(f"格挡 {block} → {next_block}")
                if energy != next_energy:
                    effects.append(f"能量 {energy} → {next_energy}")
            old_enemies = {e["s"]: e for e in raw.get("en", []) if e["al"]}
            for enemy in new.get("en", []):
                previous = old_enemies.get(enemy["s"])
                if previous and previous["n"] == enemy["n"] and previous["hp"] != enemy["hp"]:
                    effects.append(f"{zh.name(enemy['n'])} {previous['hp']} → {enemy['hp']} 生命")
        if "deck" in raw and "deck" in new:
            old_cards, new_cards = (Counter(map(tuple, item["deck"])) for item in (raw, new))
            for label, delta in (("加入", new_cards - old_cards), ("移出", old_cards - new_cards)):
                effects.extend(f"{label}「{zh.card(*c)}」×{n}" for c, n in delta.items())
    return "，".join(effects)


def render(run, output_dir=HERE, overview=()):
    result, rows = run["result"], run["rows"]
    seed = run["seed"]
    zh = Chinese(run["vocab"])
    assert [r["action"] for r in rows] == result["actions"]
    assert all(r["n"] == len(r["before"]["c"]) == len(r["candidates_en"]) for r in rows)
    floor = result["floor"]
    weight = run.get("weight", "48.9K")
    decode = run.get("decode", "直接选动作")
    has_reason = any("reason_zh" in r for r in rows)
    if has_reason:
        method = (
            f"这轮先生成理由，再结合理由给合法动作打分。记录覆盖 **{result['generated']} 条实际理由**，"
            f"其中 **{result['reason_token_limits']} 条**到达 64 token 上限。"
            "译文保留模型报出的数字、重复和含糊表达。引擎结果与理由分别展示。"
        )
    else:
        method = "这轮推理直接给合法候选打分并选动作。下文的局面、动作和结果来自原序列重放，回放没有模型生成的理由。"
    death = rows[-1]
    names = "、".join(zh.name(e["n"]) for e in death["before"]["en"] if e["al"])
    replay_wins = death["after"]["battles_won"] - rows[0]["battles_won_before"]
    output = [f"# {seed} · 第 {floor} 层中文回放", "",
              f"故障机器人 · 进阶 {run['ascension']} · 游戏 {run['version']} · Qwen3-4B {weight} · {decode}", "",
              f"引擎逐步重放了原始 **{len(rows)} 个动作**，其中 **{sum(r['n'] > 1 for r in rows)} 步**有多个候选。"
              f"赢了 **{replay_wins} 场战斗**，第 **{floor} 层**对战**{names}**时死亡。", "",
              method + "候选编号沿用引擎的从零开始索引。", "",
              f"[直接跳到致命楼层](#第-{floor}-层)", "", *overview, "## 战斗进度", "",
              "| 楼层 | 敌人 | 入场生命 | 战斗结束生命 | 结果 |", "| ---: | --- | ---: | ---: | --- |"]
    combats = [r for r in rows if r["before"].get("pl")]
    for where, fight_iter in groupby(combats, key=lambda r: r["before"]["g"][1]):
        fight = list(fight_iter)
        first, last = fight[0], fight[-1]
        enemies = "、".join(dict.fromkeys(zh.name(e["n"]) for e in first["before"]["en"] if e["al"]))
        won = last["after"]["battles_won"] > first["battles_won_before"]
        output.append(f"| {where} | {enemies} | {first['before']['g'][2]} | {last['after']['hp']} | {'胜' if won else '负'} |")
    output.append("")
    for where, segment in groupby(rows, key=lambda r: r["before"]["g"][1]):
        output.extend([f"## 第 {where} 层", ""])
        for row in segment:
            number = row["step"]
            raw = row["before"]
            nxt = rows[number + 1] if number + 1 < len(rows) else None
            turns = f" · 第 {raw['g'][7]} 回合" if raw["g"][8] else ""
            options = [zh.action(action, english) for action, english in zip(raw["c"], row["candidates_en"])]
            source = "单一合法动作" if row["n"] == 1 else f"{weight} 模型选择，{row['n']} 个候选"
            if "action_label" in row:
                source += f"，动作 {row['action_label']}"
            output.extend([f"### 步骤 {number:03d} · {PHASES[raw['d']]}{turns}", "",
                           f"**{options[row['action']]}** · {source} · {outcome(row, nxt, zh)}。", ""])
            if "reason_zh" in row:
                cap = "（原文到达 64 token 上限）" if row["hit_token_limit"] else ""
                output.extend([f"**模型理由（译文）**{cap}　{row['reason_zh']}", "",
                               "<details>", "<summary>查看模型的英文原始输出</summary>", "",
                               "~~~text", row["generated_text"], "~~~", "", "</details>", ""])
            output.extend(["<details>", "<summary>局面与合法动作</summary>", ""])
            output.extend(f"- {line}" for line in zh.state(raw))
            output.extend(["", "**全部合法动作**", ""])
            output.extend(f"- {i} {'**→ ' + text + '**' if i == row['action'] else text}"
                          for i, text in enumerate(options))
            output.extend(["", "</details>", ""])
    path = output_dir / f"{seed}_{floor}层_中文回放.md"
    path.write_text("\n".join(output), encoding="utf-8")
    print(path.name, len(rows), "steps", "fallback titles", sorted(zh.missing))


if __name__ == "__main__":
    with gzip.open(HERE / "engine_replays.json.gz", "rt", encoding="utf-8") as handle:
        for run in json.load(handle):
            render(run)
