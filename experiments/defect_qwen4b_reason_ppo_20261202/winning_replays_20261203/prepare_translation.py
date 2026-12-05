"""Translate the common quantitative Reason format and queue the remaining prose."""

from collections import Counter
import json
from pathlib import Path
import re

HERE = Path(__file__).resolve().parent
LOCALIZATION = HERE.parents[1] / "game_v01111/res/localization"
SEEDS = ("D7J65ZBA", "6BB69CEW")

NUMBER = r"([+-]*\d+(?:\.\d+)?)"
TEMPLATE = re.compile(
    rf"(.+?): active enemies' total HP {NUMBER} to {NUMBER}, player block {NUMBER}, energy {NUMBER}, "
    rf"hand size {NUMBER}, draw pile {NUMBER} to {NUMBER}\. "
    rf"Estimated HP loss if ending now: {NUMBER} versus {NUMBER} before the action\. "
    rf"Ending immediately spends no further energy and projects {NUMBER} HP loss\.?",
    re.IGNORECASE,
)


def load_names():
    names = {}
    for table, suffixes in (
        ("cards", (".title",)), ("potions", (".title",)), ("monsters", (".name",)),
        ("relics", (".title",)), ("orbs", (".title",)), ("characters", (".title",)),
        ("powers", (".title",)),
    ):
        folders = [LOCALIZATION / locale / f"{table}.json" for locale in ("eng", "zhs")]
        english, chinese = [json.loads(f.read_text(encoding="utf-8-sig")) for f in folders]
        for key, value in english.items():
            if key.endswith(suffixes) and isinstance(value, str) and key in chinese and len(value) >= 3:
                if value.lower() in {"block", "attack", "draw", "energy", "focus", "rest", "strength", "dexterity", "weak"}:
                    continue
                names.setdefault(value, chinese[key])
    names.update({"The Defect": "故障机器人", "Test Subject #C{Count}": "实验体 #C{Count}"})
    names = {en: re.sub(r"\[/?[a-zA-Z]+\]", "", zh) for en, zh in names.items()}
    matching = re.compile(r"(?<![A-Za-z0-9])(?:"
                          + "|".join(re.escape(x) for x in sorted(names, key=len, reverse=True))
                          + r")(?![A-Za-z0-9])")
    return matching, names


def parts(raw):
    body = raw.strip()
    suffix = re.search(r"(?:[ \t]*\n[ \t]*Action:[ \t]*|<\|im_end\|>|<\|endoftext\|>)+\Z", body)
    return body[:suffix.start()].strip() if suffix else body


def names_in(text, lexicon):
    pattern, names = lexicon
    return pattern.sub(lambda m: names[m.group()], text)


def template(text, lexicon):
    fields = TEMPLATE.fullmatch(text)
    if not fields:
        return None
    move, before, after, block, energy, hand, draw_before, draw_after, loss, old_loss, end = fields.groups()
    if move.lower() == "end turn":
        title = "结束回合"
    else:
        verb = re.match(r"^(play|use|select) (.+)$", move, re.IGNORECASE)
        if not verb:
            return None
        v, label = verb.groups()
        name, sep, target = label.partition(" target: ")
        title = {"play": "打出", "use": "使用", "select": "选择"}[v.lower()] + f"「{names_in(name, lexicon)}」"
        if sep:
            target = re.sub(r" slot (\d+)\Z", r"（槽位 \1）", names_in(target, lexicon))
            title += f"，目标为{target}"
        if re.search(r"[A-Za-z]{2,}", title.replace("#C{Count}", "")):
            return None
    return (f"{title}：存活敌人总生命 {before} → {after}，玩家格挡 {block}，能量 {energy}，"
            f"手牌数 {hand}，抽牌堆 {draw_before} → {draw_after}。"
            f"此时结束回合预计损失 {loss} 点生命，动作前为 {old_loss} 点。"
            f"立即结束回合不再消耗能量，预计损失 {end} 点生命。")


def main():
    lexicon = load_names()
    translations = {}
    count = Counter()
    with (HERE / "translation_pending.jsonl").open("w", encoding="utf-8") as pending:
        for seed in SEEDS:
            with (HERE / f"{seed}.jsonl").open(encoding="utf-8") as source:
                for line in source:
                    row = json.loads(line)
                    raw = row["reason_generated_text"]
                    if raw is None:
                        continue
                    key = f"{seed}:{row['step']}"
                    body = parts(raw)
                    chinese = template(body, lexicon)
                    if chinese:
                        translations[key] = chinese
                        count["template"] += 1
                    elif not body:
                        translations[key] = "空白"
                        count["empty"] += 1
                    else:
                        pending.write(json.dumps({"key": key, "text": body,
                                                  "with_terms": names_in(body, lexicon)}, ensure_ascii=False) + "\n")
                        count["pending"] += 1
    (HERE / "translation_template.json").write_text(json.dumps(translations, ensure_ascii=False), encoding="utf-8")
    print(dict(count))


if __name__ == "__main__":
    main()
