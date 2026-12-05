"""Play and replay one complete Defect A10 game with untouched Qwen3-4B."""

import argparse
from collections import Counter, deque
from itertools import product
import json
import os
from pathlib import Path
import re
from string import ascii_uppercase
import sys
import time

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

WORK = Path(__file__).resolve().parent
ROOT = WORK.parent
sys.path.insert(0, str(ROOT / "defect_clear_20261128"))
from clear_runs import ENGINE, configure_cuda, describe, env, game_vocabulary, record_battle, reset_spec, write_json
from compact_rules import CompactRenderer
from deck_strategy import StrategyRenderer


SYSTEM = """Play Slay the Spire 2 as the Defect at Ascension 10. Try to clear the run.
Choose exactly one of the listed legal moves. Read the current hand, energy, orb order, enemy intent, and any move-specific target. In combat, weigh lethal damage, incoming damage, block and longer-term scaling. Outside combat, choose a route, card or other option based on survivability and the deck's needs.
Give a brief reason grounded in the current situation, followed by a line in this exact format: Action: LABEL"""
ACTION = re.compile(r"^\s*\*{0,2}(?:final\s+)?action\s*[:：]\s*[`*\[\(]*([A-Z]{1,2})\b", re.M | re.I)


def action_labels(tokenizer):
    texts = list(ascii_uppercase) + [a + b for a, b in product(ascii_uppercase, repeat=2)]
    labels = {}
    for label in texts:
        ids = tokenizer.encode(label, add_special_tokens=False)
        if len(ids) == 1 and tokenizer.decode(ids) == label:
            labels[label] = ids[0]
    if len(labels) < 128 or len(set(labels.values())) != len(labels):
        raise ValueError("Insufficient unique single-token action identifiers")
    return labels


def choose_action(text, options):
    match = ACTION.findall(text)
    if match:
        label = match[-1].upper()
    else:
        label = text.strip().strip("`[]*").upper()
    return options.index(label) if label in options else None


def render_prompt(row, options, history, deck):
    moves = "\n".join(f"{label}: {move}" for label, move in zip(options, row["actions"]))
    lines = [row["state"]]
    if row["combat"] and deck:
        lines.append(f"Recent deck inventory: {deck}")
    if history:
        lines.append("Recent choices: " + " | ".join(history))
    if row["rules"]:
        lines.append("Relevant rules and card effects:\n" + "\n".join(row["rules"]))
    return "\n\n".join(lines) + "\n\nLegal moves:\n" + moves


@torch.inference_mode()
def policy(model, tokenizer, label_tokens, prompt, options, max_new_tokens):
    messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}]
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    inputs = tokenizer(text, return_tensors="pt", add_special_tokens=False).to("cuda")
    length = inputs.input_ids.shape[1]
    result = model.generate(**inputs, do_sample=False, max_new_tokens=max_new_tokens,
                            pad_token_id=tokenizer.pad_token_id, temperature=None, top_p=None, top_k=None)
    generated = result[0, length:]
    response = tokenizer.decode(generated, skip_special_tokens=True)
    index = choose_action(response, options)
    if index is not None:
        return index, response, False, len(generated), length

    # The same language model chooses among legal labels if its first answer breaks the format.
    suffix = tokenizer.encode("Action: ", add_special_tokens=False)
    appended = torch.tensor([suffix], dtype=torch.long, device="cuda")
    retry = torch.cat((inputs.input_ids, appended), dim=1)
    allowed = [label_tokens[label] for label in options]
    repaired = model.generate(input_ids=retry, attention_mask=torch.ones_like(retry), do_sample=False,
                              max_new_tokens=1, pad_token_id=tokenizer.pad_token_id, temperature=None,
                              top_p=None, top_k=None, prefix_allowed_tokens_fn=lambda *_: allowed)
    chosen = int(repaired[0, -1])
    if chosen not in allowed:
        raise RuntimeError("Constrained decoder did not return a legal label")
    return allowed.index(chosen), response, True, len(generated) + 1, length


def terminal(obs, capped):
    stop = "stuck" if obs.stuck else "done" if obs.done else "limit" if capped else "incomplete"
    return {"termination": stop, "floor": obs.floor, "hp": obs.hp, "steps": obs.steps,
            "win": bool(stop == "done" and obs.victory)}


def verify(trace):
    with env.VecEnv(1, labels=True) as engine:
        obs = engine.reset_some({0: reset_spec(trace["seed"])})[0]
        for i, move in enumerate(trace["actions"]):
            if obs.done or obs.stuck or not 0 <= move < obs.num_actions:
                raise ValueError(f"Replay diverged at step {i}")
            obs = engine.step([move])[0]
    if terminal(obs, trace["termination"] == "limit") != {k: trace[k] for k in ("termination", "floor", "hp", "steps", "win")}:
        raise ValueError("Replay did not reproduce the recorded outcome")


def play(args, game, version):
    configure_cuda()
    model_dir = WORK / "model"
    tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    labels = action_labels(tokenizer)
    model = AutoModelForCausalLM.from_pretrained(model_dir, local_files_only=True, dtype=torch.bfloat16,
                                                 attn_implementation="sdpa").cuda().eval()
    if model.config.hidden_size != 2560 or model.config.num_hidden_layers != 36:
        raise ValueError("Expected the Qwen3-4B backbone")
    if args.adapter:
        from train_sft import load_adapter
        model = load_adapter(model, args.adapter)
    counts = Counter()
    run = {"active_battle": None, "battles": []}
    actions = []
    history = deque(maxlen=6)
    deck = ""
    started = time.perf_counter()
    args.output.mkdir()
    with env.VecEnv(1, labels=True) as engine, (args.output / "choices.jsonl").open("x", encoding="utf-8") as log:
        keys = engine.envs[0].vocab()
        vocab = game_vocabulary(keys, ROOT / "replay_vocab.json", ENGINE / "engine/catalog/v0.111.0/catalog.json")
        renderer = StrategyRenderer(vocab, game / "res/localization/eng", ROOT / "qwen_transfer_20261128/card_variables.json")
        obs = engine.reset_some({0: reset_spec(args.seed)})[0]
        for tick in range(args.max_decisions + 1):
            record_battle(run, obs)
            if obs.done or obs.stuck or tick == args.max_decisions:
                outcome = terminal(obs, tick == args.max_decisions)
                break
            if obs.num_actions < 1 or obs.num_actions > len(labels):
                raise ValueError(f"Unexpected number of legal actions at step {tick}: {obs.num_actions}")
            if obs.num_actions == 1:
                selected = 0
                counts["forced"] += 1
            else:
                raw = describe(obs, 0, np.zeros(obs.num_actions, dtype=np.float32))
                row = renderer.render(raw)
                if len(row["actions"]) != obs.num_actions:
                    raise ValueError("Rendered actions do not match engine actions")
                options = list(labels)[:obs.num_actions]
                if not row["combat"]:
                    deck = next((line for line in row["state"].splitlines() if line.startswith("Deck:")), deck)
                prompt = render_prompt(row, options, history, deck)
                selected, response, fallback, tokens, prompt_tokens = policy(model, tokenizer, labels, prompt, options, args.max_new_tokens)
                phase = row["state"].splitlines()[0]
                counts["model_choices"] += 1
                counts["combat_choices" if row["combat"] else "macro_choices"] += 1
                counts["format_repairs"] += fallback
                counts["generated_tokens"] += tokens
                if not row["combat"]:
                    history.append(f"floor {obs.floor}: {row['actions'][selected]}")
                record = {"step": tick, "act": obs.act, "floor": obs.floor, "hp": obs.hp, "phase": phase,
                          "legal": dict(zip(options, row["actions"])), "selected": selected, "label": options[selected],
                          "response": response, "format_repair": fallback, "prompt_tokens": prompt_tokens}
                log.write(json.dumps(record, ensure_ascii=False) + "\n")
                log.flush()
            actions.append(selected)
            old_floor = obs.floor
            obs = engine.step([selected])[0]
            if obs.floor > old_floor:
                print(json.dumps({"floor": obs.floor, "hp": obs.hp, "model_choices": counts["model_choices"]}), flush=True)
    trace = {**outcome, "seed": args.seed, "game_version": version, "character": "DEFECT", "ascension": 10,
             "model": "Qwen/Qwen3-4B", "revision": (model_dir / "revision.txt").read_text().strip(),
             "weights": str(args.adapter.resolve()) if args.adapter else "original", "actions": actions,
             "battles": run["battles"], "counts": dict(counts),
             "seconds": round(time.perf_counter() - started, 2)}
    write_json(args.output / "replay.json", trace)
    verify(trace)
    summary = {k: v for k, v in trace.items() if k not in ("actions", "battles")}
    summary["replay_verified"] = True
    write_json(args.output / "summary.json", summary)
    print(json.dumps(summary), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, default=WORK / "baseline")
    p.add_argument("--adapter", type=Path)
    p.add_argument("--seed", default="Q4B0000")
    p.add_argument("--max-new-tokens", type=int, default=112)
    p.add_argument("--max-decisions", type=int, default=3000)
    args = p.parse_args()
    if args.output.exists() or min(args.max_new_tokens, args.max_decisions) <= 0:
        p.error("Use a fresh output path and positive decision budgets")
    game = WORK / "game"
    version = json.loads((game / "release_info.json").read_text(encoding="utf-8"))["version"]
    if version != "v0.111.1":
        raise ValueError(f"Unexpected game version: {version}")
    os.environ["STS2_GAME_DIR"] = str(game)
    env.DOTNET = ROOT / "dotnet/dotnet"
    play(args, game, version)


if __name__ == "__main__":
    main()
