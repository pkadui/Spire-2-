"""Normalize game terminology and locate translations that need further review."""

from collections import Counter
from decimal import Decimal
import json
import re

from prepare_translation import HERE, load_names, names_in

TERMS = [
    (r"estimated HP loss if ending now:\s*", "此时结束回合预计生命损失 "),
    (r"ending immediately spends no further energy and projects ([+-]?\d+(?:\.\d+)?) HP loss",
     r"立即结束回合不再消耗能量，预计损失 \1 点生命"),
    (r"ending immediately spends no further energy and adds block", "立即结束回合不再消耗能量，并增加格挡"),
    (r"ending immediately spends no further energy(?: and)?", "立即结束回合不再消耗能量，"),
    (r"ending immediately by end turn", "通过结束回合立即结束"),
    (r"ending immediately by cashing in the action", "结算动作后立即结束"),
    (r"ending (?:this|the) turn|end (?:this|the) turn|end turn", "结束回合"),
    (r"ending immediately", "立即结束回合"),
    (r"active enemies' total HP|主动敌人总HP|活动敌人总HP|主动敌人的总HP|活动敌人的总HP",
     "存活敌人总生命"),
    (r"active energy level", "当前能量"),
    (r"active enemies' total (attack force|attack range)", r"存活敌人总\1"),
    (r"attack force", "攻击力"),
    (r"attack range", "攻击范围"),
    (r"player attacks selected active enemy", "玩家攻击选中的存活敌人"),
    (r"player chooses 结束回合", "玩家选择结束回合"),
    (r"player draws (\d+) cards?", r"玩家抽 \1 张牌"),
    (r"([+-]?\d+(?:\.\d+)?) versus ([+-]?\d+(?:\.\d+)?) before (?:the )?action",
     r"\1，动作前为 \2"),
    (r"([+-]?\d+(?:\.\d+)?) to ([+-]?\d+(?:\.\d+)?)", r"\1 → \2"),
    (r"estimated HP loss", "预计生命损失"),
    (r"forecast:?\s*HP loss:?", "预计生命损失"),
    (r"before (?:the )?action", "动作前"),
    (r"if ending now", "若现在结束回合"),
    (r"player block", "玩家格挡"), (r"draw pile", "抽牌堆"), (r"hand size", "手牌数"),
    (r"target:\s*", "目标为"), (r" slot (\d+)", r"（槽位 \1）"),
    (r"use potion", "使用药水"), (r"play (?=[\w\u4e00-\u9fff])", "打出"),
    (r"select(?= [^:,])\s*", "选择"), (r"action:\s*", "动作："), (r"reason:\s*", "理由："),
    (r"unplayable|不可播放", "不可打出"), (r"(?<![a-z])hp loss(?![a-z])|HP损失", "生命损失"),
    (r"(?<![a-z])HP(?![a-z])", "生命"),
    (r"player uses remaining energy 0 of 3 days", "玩家使用剩余能量，3 天中的 0"),
    (r"ending with", "结束回合时剩余"), (r"shows", "显示"), (r"remaining", "剩余"),
    (r"player's upcoming active game by", "玩家即将进行的对局，通过"),
    (r"playerdef", "玩家防御"), (r"log entry", "日志条目"),
    (r"hand log", "手牌日志"), (r"selected active enemy", "选中的存活敌人"),
    (r"([+-]?\d+(?:\.\d+)?)\s*versus\s*([+-]?\d+(?:\.\d+)?)\s*(?:在行动前|之前行动|之前)",
     r"\1，动作前为 \2"),
    (r"([+-]?\d+(?:\.\d+)?)\s*(?:versus|对)\s*([+-]?\d+(?:\.\d+)?)\s*(?:之前|在行动前|动作前)",
     r"\1，动作前为 \2"),
    (r"(?<![A-Za-z])versus(?![A-Za-z])", "对比"),
    (r"to the next (?:attack|攻击)", "对应下一次攻击"),
    (r"(?<![A-Za-z])on (?=[\u4e00-\u9fff])", "针对"),
    (r"活跃敌人总生命", "存活敌人总生命"), (r"立即结束不消耗进一步能量", "立即结束回合不再消耗能量"),
    (r"(?<![A-Za-z])2nd copy", "第 2 张"), (r"2nd 格挡", "第 2 次格挡"),
    (r"(?<![A-Za-z])(?:event|level|orb)(?![A-Za-z])",
     lambda m: {"event": "事件", "level": "等级", "orb": "充能球"}[m[0].lower()]),
    (r"玩视觉目标的围棋|玩围棋（眼睛）", "打出「眼部攻击」"), (r"测试对象槽位", "实验体槽位"),
    (r"(?<![A-Za-z])ending with ([+-]?\d+(?:\.\d+)?)", r"结束回合时剩余 \1"),
    (r"创意\s*AI|创造性\s+AI", "创造性AI"),
    (r"贝肯", "呼唤"), (r"冷却液", "冷却剂"), (r"片段整理", "碎片整理"), (r"冰矛", "冰之长枪"),
    (r"(?<![A-Za-z])(?:player|block|energy|draw|hand|discard|deck|cards?|damage|cost|attack|turn|target|forecast|route)(?![A-Za-z])",
     lambda m: {"player": "玩家", "block": "格挡", "energy": "能量", "draw": "抽牌", "hand": "手牌",
                "discard": "弃牌", "deck": "牌组", "card": "卡牌", "cards": "卡牌", "damage": "伤害",
                "cost": "费用", "attack": "攻击", "turn": "回合", "target": "目标", "forecast": "预测",
                "route": "路线"}[m[0].lower()]),
]
REWRITES = [(re.compile(p, re.I), repl) for p, repl in TERMS]


def rows(path):
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines()]


def numbers(text):
    text = re.sub(r"([+-])\s+(?=\d)", r"\1", text)
    return Counter(Decimal(n) for n in re.findall(r"[+-]?\d+(?:\.\d+)?", text))


def clean(text, lexicon):
    text = names_in(text.removeprefix("译文：").strip(), lexicon)
    for pattern, repl in REWRITES:
        text = pattern.sub(repl, text)
    return text.replace(", ", "，").replace(". ", "。").replace("#C{Count}", "").strip()


def score(source, text):
    english = re.findall(r"[A-Za-z]{2,}", text.replace("创造性AI", ""))
    return sum((numbers(source) - numbers(text)).values()) + sum((numbers(text) - numbers(source)).values()), len(english)


def main():
    lexicon = load_names()
    sources = {r["key"]: r for r in rows(HERE / "translation_pending.jsonl")}
    initial = {r["key"]: r["zh"] for r in rows(HERE / "translation_model.jsonl")}
    retry_file = HERE / "translation_second.jsonl"
    retry = {r["key"]: r["zh"] for r in rows(retry_file)} if retry_file.is_file() else {}
    manual_file = HERE / "translation_manual.json"
    manual = json.loads(manual_file.read_text(encoding="utf-8")) if manual_file.is_file() else {}
    translations = {}
    pending = []
    for key, row in sources.items():
        source = row["text"]
        options = [clean(initial[key], lexicon), clean(source, lexicon)]
        if key in retry:
            options.insert(0, clean(retry[key], lexicon))
        result = manual[key] if key in manual else min(options, key=lambda cand: score(source, cand))
        translations[key] = result
        if any(score(source, result)):
            pending.append(row)
    (HERE / "translation_overrides.json").write_text(json.dumps(translations, ensure_ascii=False), encoding="utf-8")
    with (HERE / "translation_second_pending.jsonl").open("w", encoding="utf-8") as dest:
        for row in pending:
            dest.write(json.dumps(row, ensure_ascii=False) + "\n")
    print("reviewed", len(translations), "with remaining English or changed numerals", len(pending))


if __name__ == "__main__":
    main()
