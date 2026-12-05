"""Render two indexed Chinese replays from verified engine states and raw Reason logs."""

from collections import Counter
import gzip
from itertools import groupby
import json
from pathlib import Path
import re
import sys

from prepare_translation import HERE, SEEDS

sys.path.insert(0, str(HERE.parents[1] / "defect_qwen4b_a10_retry_20261201"))
from render_replay_zh import Chinese, PHASES, outcome


def jsonl(path):
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle]


def localized(text):
    return text.replace(" #C{Count}", "")


def label(record):
    if record["decision_type"] == "forced":
        return "唯一合法动作"
    if record["decision_type"] == "macro_direct":
        return f"动作40K直接选 {record['action_label']}"
    return f"Reason 战斗 PPO 选 {record['action_label']}"


def load_replay(seed):
    with gzip.open(HERE / f"{seed}_states.json.gz", "rt", encoding="utf-8") as handle:
        data = json.load(handle)
    rows = data["rows"]
    result = json.loads((HERE / f"{seed}.json").read_text(encoding="utf-8"))
    records = jsonl(HERE / f"{seed}.jsonl")
    if not result["replay_verified"] or [r["action"] for r in rows] != result["actions"]:
        raise ValueError(f"Unverified trace: {seed}")
    for state, record in zip(rows, records, strict=True):
        if (state["step"], state["action"], state["n"], state["before"]["g"][2],
            state["after"]["floor"], state["after"]["hp"], state["after"]["battles_won"]) != (
                record["step"], record["action_index"], record["candidate_count"], record["hp_before"],
                record["floor_after"], record["hp_after"], record["battles_won_after"]):
            raise ValueError(f"State differs from recorded run at {seed}/{record['step']}")
        if record.get("action_text") and record["action_text"] != state["candidates_en"][state["action"]]:
            raise ValueError(f"Action rendering differs at {seed}/{record['step']}")
    zh = Chinese(data["vocab"])
    for i, entry in enumerate(data["vocab"]):
        if entry["key"] == "POWER.HYPERBEAM_FOCUS_DOWN_POWER":
            zh.names[i] = "超能光束的集中下降"
    return result, rows, records, zh


def render(seed, translations):
    result, rows, records, zh = load_replay(seed)
    reasons = [r for r in records if r["reason_generated_text"] is not None]
    if len(reasons) != result["reason_count"]:
        raise ValueError(f"Reason count differs for {seed}")
    verdict = "通关" if result["win"] else "战败"
    last_battle = result["battles"][-1]
    last_note = f"最后一战生命 **{last_battle['hp_before']} → {last_battle['hp_after']}**。"
    if result["win"] and result["hp"] == 0 and last_battle["hp_after"] > 0:
        last_note += "过关后，终局界面的生命字段记为 0。通关和战后生命以胜利标志与战斗结束帧为准。"
    floors = sorted({row["before"]["g"][1] for row in rows})
    out = [
        f"# {seed} · Reason 战斗 PPO 中文回放", "",
        f"故障机器人 A10 · 游戏 v0.111.1 · 复跑结果 **第 {result['floor']} 层{verdict}**", "",
        f"共 **{len(rows)} 步**，赢下 **{result['battles_won']} 场战斗**，"
        f"记录 **{len(reasons)} 条 Reason**，其中 **{sum(r['reason_hit_token_limit'] for r in reasons)} 条**达到 256 token 上限。"
        f"这次与原胜局的前 **{result['shared_action_prefix_length']} 步**一致，之后出现动作分歧。", "",
        last_note, "",
        "每条 Reason 都来自这次复跑。中文保留模型原来的数字、重复和不一致，展开可查英文原文。"
        "实际执行动作和生命变化取自引擎重放。战斗外决策由动作40K直接选，单一合法动作由引擎执行。", "",
        "[直达最后一战](#第-49-层) · [逐步原始记录](./" + seed + ".jsonl)", "",
        "## 战斗进度", "",
        "| 楼层 | 敌人 | 入场生命 | 战斗结束生命 | 结果 |",
        "| ---: | --- | ---: | ---: | --- |",
    ]
    combats = [r for r in rows if r["before"].get("pl")]
    for floor, fight in groupby(combats, key=lambda r: r["before"]["g"][1]):
        moves = list(fight)
        first, last = moves[0], moves[-1]
        enemies = Counter(localized(zh.name(e["n"])) for e in first["before"]["en"] if e["al"])
        names = "、".join(n if qty == 1 else f"{n} ×{qty}" for n, qty in enemies.items())
        wins = last["after"]["battles_won"] - first["battles_won_before"]
        out.append(f"| [{floor}](#第-{floor}-层) | {names} | {first['before']['g'][2]} | "
                   f"{last['after']['hp']} | {'胜' if wins else '负'} |")
    out.extend(["", "## 按楼层查看", "",
                " · ".join(f"[{floor}](#第-{floor}-层)" for floor in floors), ""])
    for floor, group in groupby(zip(rows, records, strict=True), key=lambda pair: pair[0]["before"]["g"][1]):
        out.extend([f"## 第 {floor} 层", ""])
        for row, record in group:
            i, raw = row["step"], row["before"]
            following = rows[i + 1] if i + 1 < len(rows) else None
            options = [localized(zh.action(a, en))
                       for a, en in zip(raw["c"], row["candidates_en"], strict=True)]
            turn = f" · 第 {raw['g'][7]} 回合" if raw["g"][8] else ""
            out.extend([f"### 步骤 {i:03d} · {PHASES[raw['d']]}{turn}", "",
                        f"**实际动作**　{options[row['action']]} · {label(record)}", "",
                        f"**引擎结果**　{localized(outcome(row, following, zh))}。", ""])
            if record["reason_generated_text"] is not None:
                translated = translations[f"{seed}:{i}"]
                if not translated.strip():
                    raise ValueError(f"Missing Chinese Reason at {seed}/{i}")
                cap = "（达到 256 token 上限）" if record["reason_hit_token_limit"] else ""
                out.extend([f"**Reason 中文**{cap}　{translated}", "",
                            "<details>", "<summary>Reason 英文原文</summary>", "",
                            "~~~~text", record["reason_generated_text"], "~~~~", "", "</details>", ""])
            out.extend(["<details>", "<summary>局面与所有合法动作</summary>", ""])
            out.extend(f"- {localized(line)}" for line in zh.state(raw))
            out.extend(["", "**候选**", ""])
            labels = list(record.get("candidates", {}))
            for index, option in enumerate(options):
                a = labels[index] if labels else str(index)
                tail = f"**→ {option}**" if index == row["action"] else option
                out.append(f"- `{a}`　{tail}")
            out.extend(["", "</details>", ""])
    path = HERE / f"{seed}_中文回放.md"
    path.write_text("\n".join(out), encoding="utf-8")
    print(seed, len(rows), len(reasons), path.name, "fallback names", sorted(zh.missing))


def main():
    translated = json.loads((HERE / "translation_template.json").read_text(encoding="utf-8"))
    translated.update({row["key"]: row["zh"] for row in jsonl(HERE / "translation_model.jsonl")})
    overrides = HERE / "translation_overrides.json"
    if overrides.is_file():
        translated.update(json.loads(overrides.read_text(encoding="utf-8")))
    for seed in SEEDS:
        render(seed, translated)


if __name__ == "__main__":
    main()
