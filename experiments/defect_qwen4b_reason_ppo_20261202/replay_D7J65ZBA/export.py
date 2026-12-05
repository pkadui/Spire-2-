from collections import deque
from itertools import groupby
from pathlib import Path
import gzip
import inspect
import json
import os
import sys

import numpy as np
import torch
from torch import nn
from transformers import AutoModelForCausalLM, AutoTokenizer, StopStringCriteria

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from train import rollout, EffectRenderer, MODEL_DIR
from policy import Policy

SEED = "D7J65ZBA"


def save_trace():
    result = json.loads((HERE.parent / "output/eval/reason_ppo" / f"{SEED}.json").read_text())
    if not result["win"] or not result["replay_verified"]:
        raise ValueError("Expected a verified victory")
    game = rollout.game_setup()
    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR, local_files_only=True, padding_side="left")
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokens = rollout.label_tokens(tokenizer, rollout.action_labels(tokenizer))
    labels = tuple(tokens)
    history, deck, rows = deque(maxlen=6), "", []
    with rollout.env.VecEnv(1, labels=True) as engine:
        renderer = EffectRenderer(rollout.make_renderer(engine, game), game)
        obs = engine.reset_some({0: rollout.reset_spec(SEED)})[0]
        for number, action in enumerate(result["actions"]):
            count = obs.num_actions
            if obs.done or obs.stuck or not 0 <= action < count:
                raise ValueError(f"Replay diverged at step {number}")
            raw = rollout.describe(obs, 0, np.zeros(count))
            view = renderer.render(raw)
            if len(view["actions"]) != count:
                raise ValueError(f"Candidate mapping changed at step {number}")
            if count > 1 and not view["combat"]:
                deck = next((s for s in view["state"].splitlines() if s.startswith("Deck:")), deck)
            prompt = rollout.render_prompt(view, labels[:count], history, deck) if count > 1 else None
            if count > 1 and not view["combat"]:
                history.append(f"floor {obs.floor}: {view['actions'][action]}")
            nxt = engine.step([action])[0]
            rows.append({"step": number, "action": action, "n": count, "before": raw,
                         "after": {"floor": nxt.floor, "hp": nxt.hp, "battles_won": nxt.combats_won,
                                   "done": nxt.done}, "battles_won_before": obs.combats_won,
                         "candidates_en": view["actions"], "combat": view["combat"],
                         "prompt": prompt, "action_label": labels[action] if count > 1 else None})
            obs = nxt
        terminal = rollout.terminal(obs, False)
        if any(result[k] != v for k, v in terminal.items()) or obs.combats_won != result["battles_won"]:
            raise ValueError(f"Terminal mismatch: {terminal}")
    path = HERE / "trace.json.gz"
    with gzip.open(path.with_suffix(".tmp"), "wt", encoding="utf-8") as f:
        json.dump({"seed": SEED, "version": "v0.111.1", "ascension": 10, "result": result,
                   "vocab": renderer.vocab, "rows": rows}, f, ensure_ascii=False, separators=(",", ":"))
    path.with_suffix(".tmp").replace(path)
    print("verified trace", len(rows), terminal, flush=True)
    return tokenizer, tokens, rows


class ReplayCPU(Policy):
    def __init__(self, model, tokenizer, tokens):
        self.model, self.tokenizer = model, tokenizer
        self.action_ids = tuple(tokens.values())
        self.reason_limit = 256
        self.reason_prefix = self.encode("Reason:")
        self.separator = self.encode("\nAction:")
        self.stop = StopStringCriteria(tokenizer, "\nAction:")
        eos = model.generation_config.eos_token_id
        self.eos = [eos] if isinstance(eos, int) else eos
        self.critic = nn.Linear(model.config.hidden_size, 1)
        nn.init.zeros_(self.critic.weight)
        nn.init.zeros_(self.critic.bias)

    def pack(self, sequences, *, left=False):
        width = max(map(len, sequences))
        ids = torch.full((len(sequences), width), self.tokenizer.pad_token_id, dtype=torch.long)
        mask = torch.zeros_like(ids)
        for i, seq in enumerate(sequences):
            start = width - len(seq) if left else 0
            ids[i, start:start + len(seq)] = torch.tensor(seq)
            mask[i, start:start + len(seq)] = 1
        return {"input_ids": ids, "attention_mask": mask}


def main():
    tokenizer, tokens, rows = save_trace()
    model = AutoModelForCausalLM.from_pretrained(MODEL_DIR, local_files_only=True, dtype=torch.bfloat16,
                                                attn_implementation="sdpa")
    model = rollout.load_adapter(model, HERE.parent / "output/adapter_08.pt", training=True).eval()
    policy = ReplayCPU(model, tokenizer, tokens)
    action_labels = tuple(tokens)
    by_floor = dict((floor, list(group)) for floor, group in
                    groupby([r for r in rows if r["combat"] and r["n"] > 1],
                            key=lambda r: r["before"]["g"][1]))
    for floor, fight in by_floor.items():
        print("combat floor", floor, "moves", len(fight), "steps", fight[0]["step"], fight[-1]["step"], flush=True)
    floors = [49, 48, 17, 34]
    with (HERE / "reasons.jsonl").open("w", encoding="utf-8", buffering=1) as handle:
        for floor in floors:
            fight = by_floor.get(floor)
            if not fight:
                continue
            indices = [0, len(fight)//2, len(fight)-1]
            if floor == 49:
                indices.extend((len(fight)-3, len(fight)-2))
            selected = [fight[i] for i in sorted(set(indices))]
            contexts = [policy.encode(rollout.chat(tokenizer, r["prompt"])) for r in selected]
            with torch.inference_mode(), torch.autocast("cpu", dtype=torch.bfloat16):
                generated = inspect.unwrap(Policy.reason)(policy, contexts, [r["n"] for r in selected], sample=False)
            for r, out in zip(selected, generated, strict=True):
                body = tokenizer.decode(out["reason_ids"], skip_special_tokens=True)
                row = {"step": r["step"], "floor": floor,
                       "original_action": r["action_label"], "regenerated_action": action_labels[out["action"]],
                       "match": r["action"] == out["action"], "reason": "Reason:" + body,
                       "tokens": len(out["reason_ids"]), "capped": out["capped"]}
                print("reason", json.dumps(row, ensure_ascii=False), flush=True)
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    print("replay export complete", flush=True)


if __name__ == "__main__":
    torch.set_num_threads(6)
    torch.set_num_interop_threads(1)
    main()
