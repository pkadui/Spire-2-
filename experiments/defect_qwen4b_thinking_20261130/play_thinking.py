"""Run the original Qwen3-4B in Thinking mode against the Defect A10 engine."""

import argparse
from collections import Counter, deque
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


WORK = Path(__file__).resolve().parent
ROOT = WORK.parent
sys.path.insert(0, str(ROOT / "defect_qwen4b_lora_20261130"))
from play_base import (ENGINE, action_labels, choose_action, configure_cuda, describe, env,
                       game_vocabulary, record_battle, reset_spec, terminal, verify, write_json)
from compact_rules import CompactRenderer
from data_transfer import COMPOSITION


SYSTEM = """You control the Defect in Slay the Spire 2 on Ascension 10. Your objective is to survive the full run and defeat the final boss. At each step the engine supplies the visible state and every legal action. It will execute one selected action and then show the updated state. Use the supplied current card, relic, potion and enemy information. A summary or prior plan can be revised when new information appears.

Use a short analysis of roughly 100 words. Identify the immediate constraint, compare the strongest two legal choices, then settle on a move. Do not predict specific unknown cards or enemy actions. Distinguish effects this turn from effects that require several turns to pay off.

When finished, give one short player-facing recommendation and end with exactly one line of the form Action: LABEL, using the label from the current Legal moves list."""

COMBAT_RULES = """Combat rules and priorities
- Pay current energy costs. An X-cost card spends the available energy. A card marked unplayable cannot be played now.
- Each attack hit is separately absorbed by Block before it reduces HP. The intent format N x M means M hits of N damage. Account for visible powers and special rules. Killing an attacker can cancel its attack.
- End turn commits to enemy intents. The engine forecast is for ending now, with the current Block and orb state. Reconsider it after each action. Plan the order of draws, energy gains, attacks, Block and orb effects before ending. Use a potion when it materially improves survival or an important fight.
- At the start of a turn, Block is normally lost and energy is replenished. Cards normally left in hand go to the discard pile at end of turn. Retain keeps the stated card in hand. A depleted draw pile can be reshuffled from discard; Exhaust removes a card for this battle.
- Channel places an orb in order. A full queue evokes the oldest orb when you channel another. Some cards evoke another specified position. Use the displayed passive and evoke values. Frost grants Block, Lightning hits a random enemy, Dark stores damage, and Plasma supplies energy. Focus affects ordinary orb values but not Plasma.
- Prioritize a safe lethal or surviving this turn, then build enough damage or scaling to end the fight before taking avoidable cumulative damage."""

MACRO_RULES = """Run planning priorities
- Preserve enough current HP for the next forced fights while building a deck that can beat elites and the act boss. Compare visible reachable routes by mandatory fights, elites, access to rest or shop, and the resources available now.
- Plan combat roles across turns: early damage, reliable defense, energy and draw, then enough scaling to finish longer fights. New cards dilute existing draws. Compare each reward against skipping and name the actual weakness or synergy that justifies taking a card.
- At a shop, compare additions, removal and consumables against the cost and what the deck already does. Removing a low-impact card can improve access to useful draws. At a rest site, compare near-term survival from healing against the permanent effect of upgrading.
- Card and relic effects are provided where available. Base decisions on the visible consequences of the options."""

class FullRules(CompactRenderer):
    def rules(self, row):
        """Include all distinct visible card types and active powers."""
        hand = {(card, up): {"Damage": damage, "Block": block}
                for card, up, _, _, damage, block in row.get("hand", [])}
        offered = [obj for move in row["c"] for obj in move[1:3] if obj]
        cards = dict.fromkeys([*((obj[1], obj[3]) for obj in offered if obj[0] == 4),
                               *hand, *map(tuple, row.get("deck", [])), *map(tuple, row.get("disc", []))])
        lines = [COMPOSITION]
        for card, up in cards:
            effect = self.card_effect(card, up, hand)
            if effect:
                lines.append(effect)
        if row.get("sel") and row["sel"][0] == 5:
            options = dict.fromkeys((obj[1], obj[3]) for obj in offered if obj[0] == 4)
            for card, up in options:
                before = self.card_effect(card, up, {})
                after = self.card_effect(card, up + 1, {})
                if before and after and before.split(": ", 1)[-1] != after.split(": ", 1)[-1]:
                    lines.append(f"Upgrade preview for {self.renderer.card(card, up)}: {after}")
        extra = {obj[1] for obj in offered if obj[0] in (5, 6)}
        extra.update(obj[3][1] for obj in offered if obj[0] == 9 and isinstance(obj[3], list) and obj[3][1])
        for field in ("pot", "rel", "orb"):
            extra.update(obj[0] for obj in row.get(field, []))
        for creature in [row.get("pl", {}), *row.get("en", [])]:
            extra.update(power for power, _ in creature.get("p", []))
        lines.extend(f"{self.renderer.name(key)}: {self.renderer.rules[key]}"
                     for key in sorted(extra) if key in self.renderer.rules)
        return lines

    def render(self, row):
        rendered = super().render(row)
        if rendered["combat"]:
            discard = Counter(map(tuple, row.get("disc", [])))
            if discard:
                listed = ", ".join(f"{self.renderer.card(card, up)} x{n}" for (card, up), n in sorted(discard.items()))
                rendered["state"] += f"\nVisible discard: {listed}"
            if row.get("top"):
                known = ", ".join(self.renderer.card(card, up) for card, up in row["top"])
                rendered["state"] += f"\nKnown top of draw pile: {known}"
        return rendered


def render_prompt(row, options, deck, planning):
    lines = [row["state"], COMBAT_RULES if row["combat"] else MACRO_RULES]
    if row["combat"] and deck:
        lines.append("Deck before combat: " + deck)
    if planning:
        lines.append("Previous run decisions: " + " | ".join(planning))
    lines.append("Current card and ability effects:\n" + "\n".join(row["rules"]))
    lines.append("Legal moves:\n" + "\n".join(f"{label}: {action}" for label, action in zip(options, row["actions"])))
    return "\n\n".join(lines)


@torch.inference_mode()
def decide(model, tokenizer, label_tokens, prompt, options, budget):
    messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}]
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=True)
    tokens = tokenizer(text, add_special_tokens=False, return_tensors="pt").input_ids.cuda()
    n = tokens.shape[1]
    output = model.generate(input_ids=tokens, attention_mask=torch.ones_like(tokens), max_new_tokens=budget,
                            do_sample=True, temperature=0.6, top_p=0.95, top_k=20,
                            pad_token_id=tokenizer.pad_token_id, use_cache=True)[0, n:]
    ids = output.tolist()
    close_id = tokenizer.convert_tokens_to_ids("</think>")
    closed = close_id in ids
    thought = ids[:ids.index(close_id) + 1] if closed else ids
    public = tokenizer.decode(ids[len(thought):], skip_special_tokens=True).strip()
    selected = choose_action(public, options) if closed else None
    route = "native"
    if selected is None:
        route = "answer_format" if closed else "thinking_budget" if len(ids) == budget else "thinking_unclosed"
        # Continue the same model with its existing thought prefix and constrain just the label.
        if not closed and thought and thought[-1] in {tokenizer.eos_token_id, tokenizer.pad_token_id}:
            thought = thought[:-1]
        if not closed:
            thought = [*thought, close_id]
        suffix = tokenizer.encode("\n\nAction: ", add_special_tokens=False)
        continuation = torch.tensor([thought + suffix], dtype=tokens.dtype, device=tokens.device)
        prefix = torch.cat((tokens, continuation), dim=1)
        allowed = [label_tokens[option] for option in options]
        value = model.generate(input_ids=prefix, attention_mask=torch.ones_like(prefix), max_new_tokens=1,
                               do_sample=False, temperature=None, top_p=None, top_k=None,
                               pad_token_id=tokenizer.pad_token_id, use_cache=True,
                               prefix_allowed_tokens_fn=lambda *_: allowed)
        selected = allowed.index(int(value[0, -1]))
        public = f"Action: {options[selected]}"
    return selected, {"response": public, "decode": route, "thinking_closed": closed,
                      "thinking_tokens": len(thought), "generated_tokens": len(ids) + (route != "native"),
                      "prompt_tokens": n}


def run(args):
    configure_cuda()
    torch.manual_seed(args.sampling_seed)
    model_path = WORK / "model"
    game = WORK / "game"
    version = json.loads((game / "release_info.json").read_text(encoding="utf-8"))["version"]
    if version != "v0.111.1":
        raise ValueError(f"Unexpected game version: {version}")
    os.environ["STS2_GAME_DIR"] = str(game)
    env.DOTNET = ROOT / "dotnet/dotnet"
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    if tokenizer.decode([tokenizer.convert_tokens_to_ids("</think>")]) != "</think>":
        raise ValueError("Expected Qwen3 Thinking delimiter")
    model = AutoModelForCausalLM.from_pretrained(model_path, local_files_only=True, dtype=torch.bfloat16,
                                                attn_implementation="sdpa").cuda().eval().requires_grad_(False)
    if (model.config.hidden_size, model.config.num_hidden_layers) != (2560, 36):
        raise ValueError("Expected Qwen3-4B")
    label_tokens = action_labels(tokenizer)
    counts = Counter()
    battle = {"active_battle": None, "battles": []}
    recent = deque(maxlen=6)
    deck = ""
    actions = []
    start = time.perf_counter()
    args.output.mkdir()
    with env.VecEnv(1, labels=True) as engine, (args.output / "choices.jsonl").open("x", encoding="utf-8") as log:
        keys = engine.envs[0].vocab()
        vocab = game_vocabulary(keys, ROOT / "replay_vocab.json", ENGINE / "engine/catalog/v0.111.0/catalog.json")
        renderer = FullRules(vocab, game / "res/localization/eng", ROOT / "qwen_transfer_20261128/card_variables.json")
        obs = engine.reset_some({0: reset_spec(args.seed)})[0]
        for tick in range(args.max_decisions + 1):
            record_battle(battle, obs)
            if obs.done or obs.stuck or tick == args.max_decisions:
                result = terminal(obs, tick == args.max_decisions)
                break
            n = obs.num_actions
            if not 1 <= n <= len(label_tokens):
                raise ValueError(f"Unexpected number of candidates: {n} at step {tick}")
            if n == 1:
                selected = 0
                counts["forced"] += 1
            else:
                raw = describe(obs, 0, np.zeros(n, dtype=np.float32))
                row = renderer.render(raw)
                if len(row["actions"]) != n:
                    raise ValueError(f"Candidate mapping changed at step {tick}")
                combat = row["combat"]
                if not combat:
                    deck = next((line for line in row["state"].splitlines() if line.startswith("Deck:")), deck)
                options = list(label_tokens)[:n]
                prompt = render_prompt(row, options, deck, recent)
                budget = args.combat_budget if combat else args.macro_budget
                selected, detail = decide(model, tokenizer, label_tokens, prompt, options, budget)
                counts["combat_choices" if combat else "macro_choices"] += 1
                counts[detail["decode"]] += 1
                counts["thinking_closed"] += detail["thinking_closed"]
                counts["generated_tokens"] += detail["generated_tokens"]
                counts["thinking_tokens"] += detail["thinking_tokens"]
                if not combat:
                    recent.append(f"floor {obs.floor}: {row['actions'][selected]}")
                log.write(json.dumps({"step": tick, "act": obs.act, "floor": obs.floor, "hp": obs.hp,
                                      "phase": row["state"].splitlines()[0], "legal": dict(zip(options, row["actions"])),
                                      "selected": selected, "label": options[selected], **detail}, ensure_ascii=False) + "\n")
                log.flush()
            actions.append(selected)
            next_obs = engine.step([selected])[0]
            if next_obs.floor > obs.floor or (tick + 1) % 20 == 0:
                print(json.dumps({"seed": args.seed, "step": tick + 1, "floor": next_obs.floor, "hp": next_obs.hp,
                                  "native": counts["native"], "capped": counts["thinking_budget"],
                                  "seconds": round(time.perf_counter() - start, 2)}), flush=True)
            obs = next_obs
    trace = {**result, "seed": args.seed, "game_version": version, "character": "DEFECT", "ascension": 10,
             "model": "Qwen/Qwen3-4B", "revision": (model_path / "revision.txt").read_text().strip(),
             "weights": "original", "thinking": True, "decode": "sample", "sampling_seed": args.sampling_seed,
             "temperature": 0.6, "top_p": 0.95, "top_k": 20, "combat_budget": args.combat_budget,
             "macro_budget": args.macro_budget, "prompt_sha256": hashlib.sha256(
                 "\n".join((SYSTEM, COMBAT_RULES, MACRO_RULES)).encode()).hexdigest(),
             "actions": actions, "battles": battle["battles"], "counts": dict(counts),
             "seconds": round(time.perf_counter() - start, 2)}
    write_json(args.output / "replay.json", trace)
    verify(trace)
    summary = {k: v for k, v in trace.items() if k not in {"actions", "battles"}}
    summary.update(replay_verified=True, battle_wins=sum(row["won"] for row in battle["battles"]))
    write_json(args.output / "summary.json", summary)
    print(json.dumps(summary), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", default="Q4B0000")
    parser.add_argument("--combat-budget", type=int, default=768)
    parser.add_argument("--macro-budget", type=int, default=1024)
    parser.add_argument("--sampling-seed", type=int, default=304621)
    parser.add_argument("--max-decisions", type=int, default=3000)
    args = parser.parse_args()
    if args.output.exists() or min(args.combat_budget, args.macro_budget, args.max_decisions) <= 0:
        parser.error("Use a fresh output directory and positive budgets")
    run(args)


if __name__ == "__main__":
    main()
