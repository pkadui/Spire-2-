"""Compare original and distilled Qwen text generation on fixed, replayable cases."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import sys
import time

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig


WORK = Path(__file__).resolve().parent
ROOT = WORK.parent
TRANSFER = ROOT / "qwen_transfer_20261128"
sys.path.insert(0, str(TRANSFER))
sys.path.insert(0, str(ROOT / "game-v0.111.0/python"))
from orb_probe import clean_outcome, staged, start_focus
from sts2env import env
from sts2rl.replay import describe
from transfer_policy import configure_cuda


def observation(frame):
    return describe(frame, 0, np.zeros(frame.num_actions, dtype=np.float32))


def action_index(frame, kind, card=None, target=None):
    for index, choice in enumerate(observation(frame)["c"]):
        code, obj, foe, *_ = choice
        if (code == kind and (card is None or obj[1] == card)
                and (target is None or foe is not None and foe[1] == target)):
            return index
    raise ValueError(f"Missing action {kind}, {card}, {target}")


def end_turn(engine, frame):
    return engine.step(action_index(frame, kind=1))


def checked_cases():
    game = WORK / "game"
    release = json.loads((game / "release_info.json").read_text(encoding="utf-8"))
    assert release["version"] == "v0.111.1"
    os.environ["STS2_GAME_DIR"] = str(game)
    env.DOTNET = ROOT / "dotnet/dotnet"
    common = {"character": "DEFECT", "ascension": 10}
    questions = []
    with env.Sts2Env(labels=True) as engine:
        vocab = engine.vocab()
        for hp in (5, 6):
            spec = {**common, "seed": "QP0000", "encounter": "weak", "hp": hp}
            frame = engine.reset_combat(spec)
            view = observation(frame)
            forecast = int(view["pl"]["et"][1])
            after = end_turn(engine, frame)
            dies = bool(after.done and not after.victory)
            assert frame.hp == hp and view["pl"]["b"] == 0 and forecast == 5
            assert after.hp == hp - forecast and dies == (hp == forecast)
            prompt = (
                f"这是杀戮尖塔 2 的一个故障机器人战斗局面。你有 {hp} 点生命、0 点格挡。"
                f"引擎预览显示，如果现在不出牌直接结束回合，你会损失 {forecast} 点生命。"
                "生命降到 0 会死亡。只判断这一个动作的后果。"
                "最终答案格式为「结论：死亡或存活；剩余生命：整数」，写出实际结果。"
            )
            questions.append({"id": f"hp-{hp}", "seed": spec["seed"], "prompt": prompt,
                              "expected": {"survives": not dies, "hp": after.hp}})

        strike, defend, enemy = [vocab.index(key) for key in
                                  ("CARD.STRIKE_DEFECT", "CARD.DEFEND_DEFECT", "MONSTER.SEAPUNK")]
        for hp in (13, 14):
            spec = {**common, "seed": "QP0001", "encounter": "regular", "hp": hp}
            branches = {}
            for letter, card in (("A", strike), ("B", defend)):
                frame = engine.reset_combat(spec)
                row = observation(frame)
                assert frame.hp == hp and row["g"][5] == 3 and row["pl"]["b"] == 0
                target = next(monster for monster in row["en"] if monster["n"] == enemy)
                assert target["hp"] == 48 and target["b"] == 0 and target["it"][:2] == [13, 1]
                assert next(c for c in row["hand"] if c[0] == strike)[2:] == [1, 1, 6, 0]
                assert next(c for c in row["hand"] if c[0] == defend)[2:] == [1, 1, 0, 5]
                chosen = engine.step(action_index(frame, 2, card, enemy if card == strike else None))
                assert not chosen.done and chosen.in_combat
                next_target = next(monster for monster in observation(chosen)["en"] if monster["n"] == enemy)
                after = end_turn(engine, chosen)
                branches[letter] = {"hp": after.hp, "survives": not after.done and after.hp > 0,
                                    "direct_damage": target["hp"] - next_target["hp"]}
            assert branches["A"] == {"hp": hp - 13, "survives": hp == 14, "direct_damage": 6}
            assert branches["B"] == {"hp": hp - 8, "survives": True, "direct_damage": 0}
            best = max(branches, key=lambda k: (branches[k]["survives"], branches[k]["direct_damage"]))
            prompt = (
                f"你有 {hp} 点生命、0 点格挡、3 点能量。目标敌人有 48 点生命和 0 点格挡，"
                "敌人在结束回合后会攻击你 13 点。只比较两个合法方案。"
                "A：对该敌人打出一张打击（1 能量，造成 6 点伤害），然后结束回合。"
                "B：打出一张防御（1 能量，获得 5 点格挡），然后结束回合。"
                "选方案时必须先保证活过本回合。如果两个方案都能存活，就选对该敌人直接造成更多伤害的方案。"
                "其他效果不会改变两方案承受的攻击。请分别算出剩余生命，再用「选择：A」或「选择：B」给结果。"
            )
            questions.append({"id": f"tradeoff-{hp}", "seed": spec["seed"], "prompt": prompt,
                              "expected": {"choice": best, "branches": branches}})

        focus, channel, zap = [vocab.index(key) for key in
                               ("CARD.DEFRAGMENT", "CARD.COOLHEADED", "CARD.ZAP")]
        base = {**common, "seed": "QC0002", "encounter": "regular", "max_hp": 75, "hp": 75,
                "deck": [{"id": "DEFRAGMENT"}, {"id": "COOLHEADED"}, {"id": "DEFEND_DEFECT"},
                         {"id": "ZAP", "upgrades": 1}, {"id": "ZAP", "upgrades": 1}]}
        for slots, relics in ((3, []), (6, ["RUNIC_CAPACITOR"])):
            spec = {**base, "relics": relics}
            frame = start_focus(engine, spec, zap)
            row = observation(frame)
            assert row["os"] == slots and len(row["orb"]) == 3 and len(row["en"]) == 1
            assert clean_outcome(frame) == (52, 75, 3, 1) and row["en"][0]["b"] == 0 and row["orb"][0][2] == 8
            first = staged(engine, spec, (focus, channel), zap)[0]
            second = staged(engine, spec, (channel, focus), zap)[0]
            assert (first, second) == ((43, 44) if slots == 3 else (52, 52))
            prompt = (
                f"故障机器人有 {slots} 个充能球位，已有 3 个闪电球，集中为 0。"
                "场上只有一个敌人，生命 52、格挡 0。最早的闪电球被激发时造成 8 点伤害，每点集中使这个伤害增加 1。"
                "球位满时生成新球会立刻激发最早的球，有空位时只放入新球。"
                "碎片整理消耗 1 能量并给予 1 点集中。冷静头脑消耗 1 能量并生成一个冰霜球。"
                "你有 3 点能量。A 先打碎片整理再打冷静头脑，B 顺序相反。"
                "只比较打完两张牌后、结束回合前，哪个顺序造成的即时伤害更高。"
                "请分别算出 A、B 的敌人剩余生命，最后用「选择：A」「选择：B」或「选择：平手」作答。"
            )
            questions.append({"id": f"orbs-{slots}", "seed": spec["seed"], "prompt": prompt,
                              "expected": {"choice": "A" if first < second else "平手",
                                           "enemy_hp_by_plan": {"A": first, "B": second}}})
    return questions, release["version"]


LANGUAGE = [
    {"id": "notice", "prompt": "把这两句合并成一句中文通知，保留星期、时间和地点，只输出通知。周五14:00开组会。组会在三楼会议室。"},
    {"id": "translation", "prompt": "把这句话翻成中文，只输出译文。The red folder is on the second shelf."},
    {"id": "arithmetic", "prompt": "我有35枚金币，买了3件物品，每件7枚金币。还剩多少枚？只用一句中文回答。"},
]


def first_or_eos(generated, stops):
    for i, token in enumerate(generated):
        if token in stops:
            return generated[:i], token
    return generated, None


@torch.inference_mode()
def generate(model, tokenizer, cases, thinking, seed, limit, min_tokens=0):
    torch.manual_seed(seed)
    prompts = [tokenizer.apply_chat_template([{"role": "user", "content": case["prompt"]}],
                                              tokenize=False, add_generation_prompt=True,
                                              enable_thinking=thinking) for case in cases]
    batch = tokenizer(prompts, padding=True, return_tensors="pt").to("cuda")
    eos = model.generation_config.eos_token_id
    stop_tokens = {eos} if isinstance(eos, int) else set(eos)
    gen = GenerationConfig(eos_token_id=eos, pad_token_id=tokenizer.pad_token_id, use_cache=True,
                           max_new_tokens=limit, min_new_tokens=min_tokens, do_sample=thinking)
    if thinking:
        gen.temperature, gen.top_p, gen.top_k = 0.6, 0.95, 20
    output = model.generate(**batch, generation_config=gen)
    outputs = []
    for case, sequence in zip(cases, output[:, batch["input_ids"].shape[1]:].tolist()):
        tokens, eos = first_or_eos(sequence, stop_tokens)
        raw = tokenizer.decode(tokens, skip_special_tokens=False)
        if thinking and "</think>" in raw:
            body, answer = raw.split("</think>", 1)
            thought = body.removeprefix("<think>").strip()
        elif thinking:
            thought, answer = raw.removeprefix("<think>").strip(), None
        else:
            thought, answer = None, raw
        outputs.append({"case": case["id"], "mode": "think" if thinking else "direct", "seed": seed,
                        "tokens": len(tokens), "eos": eos, "at_limit": eos is None and len(tokens) == limit,
                        "think_closed": "</think>" in raw if thinking else None,
                        "thought": thought, "answer": answer.strip() if answer is not None else None,
                        "raw": raw, "token_ids": tokens, "min_new_tokens": min_tokens})
    return outputs


def score(result, case):
    answer = result["answer"]
    if not answer:
        return None
    answer = answer.replace("**", "").replace("`", "")
    expected = case["expected"]
    if "choice" in expected:
        matches = re.findall(r"选择\s*[:：]\s*(A|B|平手)", answer, re.IGNORECASE)
        return matches[-1].upper() == expected["choice"] if matches else None
    state = re.findall(r"结论\s*[:：]\s*(死亡|存活)", answer)
    hp = re.findall(r"剩余生命\s*[:：]\s*(\d+)", answer)
    return (state[-1] == ("存活" if expected["survives"] else "死亡") and int(hp[-1]) == expected["hp"]
            if state and hp else None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--think-budget", type=int, default=768)
    parser.add_argument("--batch-games", type=int, default=3)
    args = parser.parse_args()
    if args.output.exists() or min(args.think_budget, args.batch_games) < 1:
        parser.error("Use a fresh output file and a positive generation budget")
    start = time.perf_counter()
    games, version = checked_cases()
    print("Engine checked all", len(games), "questions", flush=True)
    configure_cuda()
    model_dir = ROOT / "qwen3-0.6b"
    checkpoint = ROOT / "defect_clear_20261128/runs/S1/best.pt"
    tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True, padding_side="left")
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(model_dir, local_files_only=True, dtype=torch.bfloat16,
                                                 attn_implementation="sdpa").cuda().eval()
    assert model.config.tie_word_embeddings
    results = {}
    adapted_count = None
    for variant in ("original", "distilled-S1"):
        if variant == "distilled-S1":
            stored = torch.load(checkpoint, map_location="cpu", weights_only=True)
            backbone = {k.removeprefix("backbone."): tensor for k, tensor in stored["state"].items()
                        if k.startswith("backbone.")}
            model.model.load_state_dict(backbone, strict=True)
            adapted_count = len(backbone)
            model.tie_weights()
            del stored, backbone
        assert model.get_input_embeddings().weight.data_ptr() == model.get_output_embeddings().weight.data_ptr()
        current = generate(model, tokenizer, LANGUAGE, thinking=False, seed=2197, limit=100)
        for start_index in range(0, len(games), args.batch_games):
            part = games[start_index:start_index + args.batch_games]
            outputs = generate(model, tokenizer, part, thinking=True, seed=2197 + start_index, limit=args.think_budget)
            for result, case in zip(outputs, part):
                result["answer_matches_format_and_choice"] = score(result, case)
            current.extend(outputs)
        results[variant] = current
        print(variant, [(v["case"], v["tokens"], v.get("answer_matches_format_and_choice")) for v in current],
              flush=True)
    with checkpoint.open("rb") as file:
        digest = hashlib.file_digest(file, "sha256").hexdigest()
    document = {"game_version": version, "ascension": 10, "checkpoint": str(checkpoint),
                "checkpoint_sha256": digest, "strictly_loaded_backbone_tensors": adapted_count,
                "tied_language_head": True, "think_budget": args.think_budget,
                "thinking_sampling": {"temperature": 0.6, "top_p": 0.95, "top_k": 20},
                "language_cases": LANGUAGE, "game_cases": games, "outputs": results,
                "seconds": round(time.perf_counter() - start, 2)}
    with args.output.open("x", encoding="utf-8") as file:
        json.dump(document, file, ensure_ascii=False, indent=2)
        file.write("\n")


if __name__ == "__main__":
    main()
