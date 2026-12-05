"""Rerun the two verified PPO winners and record actual model outputs."""

from collections import deque
from contextlib import ExitStack
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch
from transformers import AutoTokenizer

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from train import MAINLINE, MAX_DECISIONS, MODEL_DIR, ROOT, EffectRenderer, Policy, log, rollout, save, sha256, update_battle

SEEDS = ("D7J65ZBA", "6BB69CEW")


def evaluate(policy, game, original, output):
    completed = {}
    started = time.monotonic()
    active = {i: {"seed": seed, "history": deque(maxlen=6), "deck": "", "actions": [],
                  "battle": None, "battles": [], "reason_count": 0} for i, seed in enumerate(SEEDS)}
    with ExitStack() as stack:
        records = {i: stack.enter_context((output / f"{seed}.jsonl").open("x", encoding="utf-8", buffering=1))
                   for i, seed in enumerate(SEEDS)}
        engine = stack.enter_context(rollout.env.VecEnv(len(SEEDS), labels=True))
        renderer = EffectRenderer(rollout.make_renderer(engine, game), game)
        frames = engine.reset_some({i: rollout.reset_spec(seed) for i, seed in enumerate(SEEDS)})
        tick = 0
        while active:
            moves = [None] * len(SEEDS)
            pending, combat, macro = {}, [], []
            for i, state in list(active.items()):
                obs = frames[i]
                capped = len(state["actions"]) >= MAX_DECISIONS
                update_battle(state, obs, False, capped)
                seed = state["seed"]
                if obs.done or obs.stuck or capped:
                    trace = state["actions"]
                    prior = original[seed]["actions"]
                    prefix = next((n for n, (old, new) in enumerate(zip(prior, trace)) if old != new),
                                  min(len(prior), len(trace)))
                    result = {"seed": seed, **rollout.terminal(obs, capped), "actions": trace,
                              "battles_won": obs.combats_won, "battles": state["battles"],
                              "reason_count": state["reason_count"], "same_actions_as_original": trace == prior,
                              "shared_action_prefix_length": prefix,
                              "seconds": round(time.monotonic() - started, 2)}
                    rollout.verify(result)
                    result["replay_verified"] = True
                    save(output / f"{seed}.json", result)
                    completed[seed] = result
                    del active[i]
                    log("game", seed=seed, floor=obs.floor, win=result["win"],
                        reason_count=result["reason_count"], same_actions_as_original=trace == prior)
                    continue
                count = obs.num_actions
                record = {"seed": seed, "step": len(state["actions"]), "floor": obs.floor,
                          "hp_before": obs.hp, "candidate_count": count, "reason_generated_text": None}
                pending[i] = record
                if count == 1:
                    moves[i] = 0
                    record["decision_type"] = "forced"
                    continue
                if not 1 < count <= len(policy.labels):
                    raise ValueError(f"{seed}: unexpected candidate count {count}")
                raw = rollout.describe(obs, 0, np.zeros(count))
                view = renderer.render(raw)
                if len(view["actions"]) != count or bool(state["battle"]) != bool(view["combat"]):
                    raise ValueError(f"{seed}: incompatible state and candidate rendering")
                if not view["combat"]:
                    state["deck"] = next((s for s in view["state"].splitlines() if s.startswith("Deck:")), state["deck"])
                legal = policy.labels[:count]
                text = rollout.render_prompt(view, legal, state["history"], state["deck"])
                chat = rollout.chat(policy.tokenizer, text)
                ids = policy.encode(chat)
                prefix = "Reason:" if view["combat"] else "Action:"
                record.update(decision_type="combat_reason" if view["combat"] else "macro_direct",
                              decision_phase=raw["d"], model_input=chat + prefix,
                              candidates=dict(zip(legal, view["actions"], strict=True)))
                (combat if view["combat"] else macro).append((i, ids, count))

            if combat:
                answers = policy.reason([r[1] for r in combat], [r[2] for r in combat], sample=False)
                for (i, _, _), answer in zip(combat, answers, strict=True):
                    moves[i] = answer["action"]
                    tokens = answer["reason_ids"]
                    pending[i].update(reason_generated_ids=tokens, reason_generated_text=policy.tokenizer.decode(
                        tokens, skip_special_tokens=False, clean_up_tokenization_spaces=False),
                        reason_hit_token_limit=answer["capped"])
                    active[i]["reason_count"] += 1
            if macro:
                actions = policy.macro([r[1] for r in macro], [r[2] for r in macro])
                for (i, _, _), action in zip(macro, actions, strict=True):
                    moves[i] = action
                    label = policy.labels[action]
                    active[i]["history"].append(f"floor {frames[i].floor}: {pending[i]['candidates'][label]}")
            if not active:
                break
            frames = engine.step(moves)
            for i, state in active.items():
                move, record, after = moves[i], pending[i], frames[i]
                state["actions"].append(move)
                record.update(action_index=move, hp_after=after.hp, floor_after=after.floor,
                              battles_won_after=after.combats_won)
                if "candidates" in record:
                    record["action_label"] = policy.labels[move]
                    record["action_text"] = record["candidates"][record["action_label"]]
                records[i].write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
            tick += 1
            if tick % 32 == 0:
                log("progress", seconds=round(time.monotonic() - started, 1),
                    active=[{"seed": st["seed"], "steps": len(st["actions"]), "floor": frames[i].floor,
                             "reason_count": st["reason_count"]} for i, st in active.items()])
    return completed


def main():
    output = HERE / "output"
    output.mkdir(exist_ok=False)
    prior = HERE.parent / "output"
    config = json.loads((prior / "config.json").read_text(encoding="utf-8"))
    original = {seed: json.loads((prior / "eval/reason_ppo" / f"{seed}.json").read_text(encoding="utf-8"))
                for seed in SEEDS}
    if any(not (r["win"] and r["replay_verified"]) for r in original.values()):
        raise ValueError("The requested seeds must be verified prior wins")
    source = json.loads(MAINLINE.read_text(encoding="utf-8"))
    initial = ROOT / source["adapter"]
    tuned = prior / "adapter_08.pt"
    if sha256(initial) != config["source_sha256"] or config["rounds"] != 8 or config["reason_tokens"] != 256:
        raise ValueError("Original evaluation settings do not match")
    game = rollout.game_setup()
    rollout.configure_cuda()
    torch.manual_seed(config["seed"])
    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR, local_files_only=True, padding_side="left")
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    labels = rollout.label_tokens(tokenizer, rollout.action_labels(tokenizer))
    model = rollout.load_adapter(rollout.new_model(), initial, training=True).eval()
    policy = Policy(model, tokenizer, labels, config["reason_tokens"])
    adapter = torch.load(tuned, map_location="cpu", weights_only=True)
    trainable = {n: p for n, p in model.named_parameters() if p.requires_grad}
    if trainable.keys() != adapter["parameters"].keys():
        raise ValueError("Unexpected final PPO adapter parameter names")
    with torch.no_grad():
        for name, weight in adapter["parameters"].items():
            trainable[name].copy_(weight)
    settings = {"seeds": list(SEEDS), "version": config["version"], "ascension": config["ascension"],
                "reason_tokens": config["reason_tokens"], "sample": False, "parallel": len(SEEDS),
                "original_eval_parallel": config["parallel"], "ppo_sha256": sha256(tuned),
                "macro_sha256": sha256(initial)}
    save(output / "config.json", settings)
    log("ready", **settings)
    completed = evaluate(policy, game, original, output)
    save(output / "summary.json", {"settings": settings, "games": {
        seed: {k: v for k, v in result.items() if k not in ("actions", "battles")}
        for seed, result in completed.items()}})
    log("complete", wins=sum(r["win"] for r in completed.values()))


if __name__ == "__main__":
    main()
