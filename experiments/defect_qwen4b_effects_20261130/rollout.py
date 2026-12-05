"""Collect Qwen3-4B trajectories and score each decision with AlphaDefect."""

import argparse
from collections import Counter, deque
import gzip
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch
from transformers import AutoTokenizer

WORK = Path(__file__).resolve().parent
ROOT = WORK.parent
PREVIOUS = ROOT / "defect_qwen4b_lora_20261130_20k"
ADAPTER = WORK / "source_adapter.pt"
TEACHER = ROOT / "teacher_audit/student_e_v165018.pt"
EVAL_SEEDS = tuple(f"Q4V{i:04d}" for i in range(12))
sys.path[:0] = [str(PREVIOUS), str(ROOT / "defect_distill_scale_20261129")]
from play_base import (ENGINE, StrategyRenderer, action_labels, choose_action, configure_cuda, describe,
                       env, game_vocabulary, render_prompt, reset_spec, terminal, verify, write_json)
from train_sft import chat, load_adapter, new_model
from collect_teacher import load_teacher, probabilities
from sts2rl.greedy import equivalence_classes, merged_argmax


def game_setup():
    game = PREVIOUS / "game"
    assert json.loads((game / "release_info.json").read_text())["version"] == "v0.111.1"
    env.DOTNET = ROOT / "dotnet/dotnet"
    os.environ["STS2_GAME_DIR"] = str(game)
    return game


def make_renderer(engine, game):
    vocab = game_vocabulary(engine.envs[0].vocab(), ROOT / "replay_vocab.json",
                            ENGINE / "engine/catalog/v0.111.0/catalog.json")
    return StrategyRenderer(vocab, game / "res/localization/eng", ROOT / "qwen_transfer_20261128/card_variables.json")


def load_policy(adapter):
    configure_cuda()
    torch.set_num_threads(2)
    tokenizer = AutoTokenizer.from_pretrained(PREVIOUS / "model", local_files_only=True, padding_side="left")
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer, load_adapter(new_model(), adapter)


def label_tokens(tokenizer, labels):
    prefix = tokenizer.encode("Action:", add_special_tokens=False)
    tokens = {}
    for label in labels:
        ids = tokenizer.encode("Action: " + label, add_special_tokens=False)
        if ids[:-1] == prefix:
            tokens[label] = ids[-1]
    if len(set(tokens.values())) != len(tokens):
        raise ValueError("Duplicate action tokens")
    return tokens


@torch.inference_mode()
def predict(model, tokenizer, prompts, options, tokens, *, action_first):
    chats = [chat(tokenizer, p) for p in prompts]
    found = [None] * len(chats)
    if not action_first:
        batch = tokenizer(chats, padding=True, add_special_tokens=False, return_tensors="pt").to("cuda")
        result = model.generate(**batch, do_sample=False, max_new_tokens=96, use_cache=True,
                                pad_token_id=tokenizer.pad_token_id, temperature=None, top_p=None, top_k=None)
        bodies = tokenizer.batch_decode(result[:, batch.input_ids.shape[1]:], skip_special_tokens=True)
        found = [choose_action(body, legal) for body, legal in zip(bodies, options)]
    retry = [i for i, a in enumerate(found) if a is None]
    if retry:
        # Match training's separate tokenization of the chat and assistant answer.
        suffix = tokenizer.encode("Action:", add_special_tokens=False)
        inputs = [tokenizer.encode(chats[i], add_special_tokens=False) + suffix for i in retry]
        batch = tokenizer.pad({"input_ids": inputs}, padding=True, return_tensors="pt").to("cuda")
        hidden = model.model(**batch, use_cache=False).last_hidden_state[:, -1]
        scores = model.get_output_embeddings()(hidden)
        for logits, i in zip(scores, retry):
            found[i] = int(logits[[tokens[label] for label in options[i]]].argmax())
    return found


def save_jsonl(path, rows):
    temp = path.with_suffix(".tmp")
    with gzip.open(temp, "wt", encoding="utf-8", compresslevel=4) as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
    temp.replace(path)


def run(args):
    game = game_setup()
    tokenizer, student = load_policy(args.adapter)
    available = label_tokens(tokenizer, action_labels(tokenizer))
    labels = list(available)[:args.label_limit]
    tokens = {label: available[label] for label in labels}
    if args.collect:
        teacher, config = load_teacher(TEACHER)
        teacher.cuda()
    parallel = args.parallel
    seeds = [f"Q4P{i:05d}" for i in range(args.max_seeds)] if args.collect else list(EVAL_SEEDS)[:args.eval_count]
    args.output.mkdir(exist_ok=True)
    start = time.perf_counter()
    previous = []
    for path in sorted(args.output.glob("Q4P*.jsonl.gz")):
        with gzip.open(path, "rt", encoding="utf-8") as handle:
            previous.append(json.loads(next(handle)))
    assigned = {row["seed"] for row in previous}
    seeds = [seed for seed in seeds if seed not in assigned]
    summaries = list(previous)
    captured = sum(row["multi_action"] for row in previous if row["termination"] == "done")
    if args.collect and captured >= args.collect:
        if not (args.output / "summary.json").is_file():
            write_json(args.output / "summary.json", {"runs": summaries, "decisions": captured,
                                                      "wins": sum(r["win"] for r in summaries)})
        return
    for start_seed in range(0, len(seeds), parallel):
        wave = seeds[start_seed:start_seed + parallel]
        # A fresh engine process per seed keeps run-specific counters independent.
        with env.VecEnv(len(wave), labels=True) as engine:
            renderer = make_renderer(engine, game)
            if args.effects:
                from effect_data import EffectRenderer
                renderer = EffectRenderer(renderer, game)
            active = {i: {"seed": seed, "rows": [], "actions": [], "history": deque(maxlen=6), "deck": ""}
                      for i, seed in enumerate(wave)}
            result = engine.reset_some({i: reset_spec(seed) for i, seed in enumerate(wave)})
            while active:
                for i in list(active):
                    obs = result[i]
                    state = active[i]
                    capped = len(state["actions"]) >= args.max_decisions
                    if not (obs.done or obs.stuck or capped):
                        continue
                    del active[i]
                    summary = {"seed": state["seed"], **terminal(obs, capped),
                               "multi_action": len(state["rows"]), "actions": state["actions"],
                               "battles_won": obs.combats_won}
                    if args.collect:
                        save_jsonl(args.output / (state["seed"] + ".jsonl.gz"), [summary, *state["rows"]])
                    else:
                        verify(summary)
                        summary["replay_verified"] = True
                        write_json(args.output / (state["seed"] + ".json"), summary)
                    summaries.append(summary)
                    if summary["termination"] == "done":
                        captured += summary["multi_action"]
                if not active:
                    break
                ids = [i for i in active if result[i].num_actions > 1]
                actions = [None] * len(wave)
                if ids:
                    obs = [result[i] for i in ids]
                    raws = [describe(o, 0, np.zeros(o.num_actions)) for o in obs]
                    rendered = [renderer.render(raw) for raw in raws]
                    options = [labels[:o.num_actions] for o in obs]
                    if any(o.num_actions > len(tokens) or len(r["actions"]) != o.num_actions for o, r in zip(obs, rendered)):
                        raise ValueError("Candidate mapping or token limit exceeded")
                    prompts = []
                    for i, row, legal in zip(ids, rendered, options):
                        state = active[i]
                        if not row["combat"]:
                            state["deck"] = next((line for line in row["state"].splitlines() if line.startswith("Deck:")), state["deck"])
                        prompts.append(render_prompt(row, legal, state["history"], state["deck"]))
                    picked = predict(student, tokenizer, prompts, options, tokens, action_first=args.action_first)
                    labels_p = probabilities(obs, teacher, config, "cuda") if args.collect else [None] * len(ids)
                    for i, o, raw, row, move, teacher_p in zip(ids, obs, raws, rendered, picked, labels_p):
                        actions[i] = move
                        state = active[i]
                        if args.collect:
                            target = merged_argmax(o, teacher_p)
                            raw.update(a=target, executed=move, pr=teacher_p.tolist(),
                                       eq=equivalence_classes(o), step=len(state["actions"]))
                            state["rows"].append(raw)
                        if not row["combat"]:
                            state["history"].append(f"floor {o.floor}: {row['actions'][move]}")
                for i, state in active.items():
                    if result[i].num_actions == 1:
                        actions[i] = 0
                    if actions[i] is None:
                        raise RuntimeError(f"No legal decision for {state['seed']}")
                    state["actions"].append(actions[i])
                result = engine.step(actions)
        print(json.dumps({"completed": len(summaries), "collected": captured,
                          "wins": sum(r["win"] for r in summaries), "seconds": round(time.perf_counter()-start, 2)}),
              flush=True)
        if args.collect and captured >= args.collect:
            break
    if args.collect and captured < args.collect:
        raise RuntimeError(f"Only captured {captured} decisions")
    write_json(args.output / "summary.json", {"runs": summaries, "decisions": captured,
                                              "wins": sum(r["win"] for r in summaries),
                                              "seconds": round(time.perf_counter()-start, 2)})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--adapter", type=Path, default=ADAPTER)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--collect", type=int, default=0)
    p.add_argument("--parallel", type=int, default=16)
    p.add_argument("--label-limit", type=int, default=128)
    p.add_argument("--max-seeds", type=int, default=384)
    p.add_argument("--max-decisions", type=int, default=2000)
    p.add_argument("--eval-count", type=int, default=len(EVAL_SEEDS))
    p.add_argument("--action-first", action="store_true")
    p.add_argument("--effects", action="store_true")
    args = p.parse_args()
    if min(args.parallel, args.label_limit, args.max_decisions, args.eval_count, args.max_seeds) <= 0:
        p.error("Budgets must be positive")
    run(args)


if __name__ == "__main__":
    main()
