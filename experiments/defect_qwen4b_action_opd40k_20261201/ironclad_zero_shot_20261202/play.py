"""Run the final Defect adapter zero-shot on Ironclad at A0 and A10, in two modes."""

from collections import Counter, deque
import json
from pathlib import Path
import re
import sys
import time

import numpy as np

WORK = Path(__file__).resolve().parent
EXPERIMENT = WORK.parent
ROOT = EXPERIMENT.parent
A10 = ROOT / "a10_benchmark_50"
sys.path[:0] = [str(A10 / "results_reason256_20261201"), str(A10)]
from run_benchmark import MAX_DECISIONS, rollout, save, sha256, spec
from reason_benchmark import ReasonDecoder, score_in_batches
from data_transfer import COMPOSITION
from effect_data import EffectRenderer, resolve_relic
from play_base import SYSTEM as DEFECT_SYSTEM

CHARACTER = "IRONCLAD"
SEED = "J4T9KM3C"
REASON_LIMIT = 256
DIFFICULTIES = (0, 10)
MODES = ("direct", "reason256")
SYSTEM = DEFECT_SYSTEM.replace("the Defect at Ascension 10", "the Ironclad at the displayed Ascension").replace(
    "orb order", "active powers"
)
ORB_PROFILE = re.compile(r", (?:Frost|Lightning|Dark|Plasma|Focus|evoke) 0(?=,|\.)")


def chat(tokenizer, prompt):
    return tokenizer.apply_chat_template(
        [{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}],
        tokenize=False, add_generation_prompt=True, enable_thinking=False,
    )


class IroncladRenderer(EffectRenderer):
    def render_state(self, raw, difficulty):
        rendered = super().render(raw)
        phase, details = rendered["state"].split("\n", 1)
        if not details.startswith("Defect "):
            raise ValueError("Unexpected inherited character header")
        details = "Ironclad " + details.removeprefix("Defect ")
        no_orbs = not raw.get("orb") and not raw.get("os")
        if no_orbs:
            details = "\n".join(line for line in details.splitlines() if not line.startswith("Orbs "))
            details = re.sub(r"(?m)^End turn forecast: Frost block 0(?:\.0+)?, HP loss ",
                             "End turn forecast: HP loss ", details)
            details = "\n".join(ORB_PROFILE.sub("", line) if line.startswith("Visible deck role counts") else line
                                for line in details.splitlines())
            rendered["rules"] = [r for r in rendered["rules"] if r != COMPOSITION]
        # Use the game's own descriptions for visible powers and the starting relic.
        visible_powers = {key for enemy in raw.get("en", ()) if enemy["al"] for key, _ in enemy["p"]}
        extra = [f"{self.title(k)}: {self.names.rules[k]}" for k in sorted(visible_powers)
                 if k in self.names.rules]
        for i, _ in raw["rel"]:
            if self.vocab[i]["key"] == "RELIC.BURNING_BLOOD":
                effect = resolve_relic(self.relic_text["BURNING_BLOOD.description"],
                                       dict(self.relic_values.get("RELIC.BURNING_BLOOD", ())))
                if effect:
                    extra.append(f"{self.title(i)}: {effect}")
        rendered["rules"] = list(dict.fromkeys([*rendered["rules"], *extra]))
        rendered["state"] = f"{phase}\n{details}\nAscension: {difficulty}."
        return rendered


def reset_spec(ascension):
    return {**rollout.reset_spec(SEED), "character": CHARACTER, "ascension": ascension}


def opening(frame, keys):
    raw = rollout.describe(frame, 0, np.zeros(frame.num_actions))
    deck = Counter(keys[i] for i, _ in raw["deck"])
    if deck["CARD.BASH"] != 1 or not deck["CARD.STRIKE_IRONCLAD"] or deck["CARD.ZAP"]:
        raise RuntimeError(f"Unexpected Ironclad starting deck {deck}")
    return dict(deck)


def preflight(game):
    with rollout.env.VecEnv(len(DIFFICULTIES), labels=True) as engine:
        frames = engine.reset_some({i: reset_spec(a) for i, a in enumerate(DIFFICULTIES)})
        keys = engine.envs[0].vocab()
        renderer = IroncladRenderer(rollout.make_renderer(engine, game), game)
        for i, difficulty in enumerate(DIFFICULTIES):
            frame = frames[i]
            start = opening(frame, keys)
            for _ in range(8):
                raw = rollout.describe(frame, 0, np.zeros(frame.num_actions))
                view = renderer.render_state(raw, difficulty)
                assert len(view["actions"]) == frame.num_actions
                assert view["state"].splitlines()[1].startswith("Ironclad ")
                if view["combat"]:
                    break
                frame = engine.step([0 if i == slot else None for slot in range(len(DIFFICULTIES))])[i]
            else:
                raise RuntimeError(f"No opening battle reached for A{difficulty}")
            print(json.dumps({"preflight": difficulty, "hp": frame.hp, "starting_deck": start,
                              "battle_rules": view["rules"][:6]}), flush=True)


def verify(result):
    with rollout.env.VecEnv(1, labels=True) as engine:
        frame = engine.reset_some({0: reset_spec(result["ascension"])})[0]
        for i, action in enumerate(result["actions"]):
            if frame.done or frame.stuck or not 0 <= action < frame.num_actions:
                raise ValueError(f"Replay diverged at step {i}")
            frame = engine.step([action])[0]
    expected = rollout.terminal(frame, result["termination"] == "limit")
    if any(result[k] != v for k, v in expected.items()) or frame.combats_won != result["battles_won"]:
        raise ValueError("Replay did not reproduce the recorded result")


def completed_path(mode, difficulty):
    return WORK / f"{mode}_A{difficulty}.json"


def finish(mode, state, frame, checkpoint, started):
    choices = [r for r in state["rows"] if "reason_used" in r]
    report = {"character": CHARACTER, "game_version": "v0.111.1", "seed": SEED,
              "ascension": state["difficulty"], "mode": mode, "adapter": checkpoint,
              **rollout.terminal(frame, len(state["actions"]) >= MAX_DECISIONS),
              "battles_won": frame.combats_won, "actions": state["actions"],
              "model_decisions": sum("prompt" in r for r in state["rows"]), "reasons": len(choices),
              "reason_token_limits": sum(r["hit_token_limit"] for r in choices),
              "reason_token_limit": REASON_LIMIT if mode == "reason256" else None,
              "seconds": round(time.monotonic() - started, 1)}
    verify(report)
    report["replay_verified"] = True
    path = completed_path(mode, state["difficulty"])
    rollout.save_jsonl(path.with_suffix(".jsonl.gz"), [report, *state["rows"]])
    save(path, report)
    print(json.dumps({"completed": {k: v for k, v in report.items() if k != "actions"}}), flush=True)


def play(mode, difficulties, game, tokenizer, model, tokens, checkpoint):
    started = time.monotonic()
    decoder = ReasonDecoder(model, tokenizer, tokens, REASON_LIMIT) if mode == "reason256" else None
    active = {i: {"difficulty": a, "history": deque(maxlen=6), "deck": "", "actions": [], "rows": []}
              for i, a in enumerate(difficulties)}
    print(json.dumps({"mode": mode, "ascensions": difficulties}), flush=True)
    with rollout.env.VecEnv(len(difficulties), labels=True) as engine:
        frames = engine.reset_some({i: reset_spec(a) for i, a in enumerate(difficulties)})
        renderer = IroncladRenderer(rollout.make_renderer(engine, game), game)
        for frame in frames.values():
            opening(frame, engine.envs[0].vocab())
        while active:
            batch = []
            decisions = {}
            for i, state in list(active.items()):
                frame = frames[i]
                if frame.done or frame.stuck or len(state["actions"]) >= MAX_DECISIONS:
                    finish(mode, state, frame, checkpoint, started)
                    del active[i]
                    continue
                n = frame.num_actions
                if n == 1:
                    decisions[i] = {"action": 0}
                    continue
                if not 1 < n <= len(tokens):
                    raise ValueError(f"Invalid legal move count {n}")
                raw = rollout.describe(frame, 0, np.zeros(n))
                view = renderer.render_state(raw, state["difficulty"])
                if len(view["actions"]) != n:
                    raise ValueError("Renderer changed the legal indices")
                if not view["combat"]:
                    state["deck"] = next((s for s in view["state"].splitlines() if s.startswith("Deck:")), state["deck"])
                labels = tuple(tokens)[:n]
                prompt = rollout.render_prompt(view, labels, state["history"], state["deck"])
                batch.append((i, prompt, labels, view))
            if batch:
                prompts, legal = [x[1] for x in batch], [x[2] for x in batch]
                if decoder is None:
                    picked = rollout.predict(model, tokenizer, prompts, legal, tokens, action_first=True)
                    answers = [{"action": x} for x in picked]
                else:
                    answers = score_in_batches(decoder, prompts, legal)
                for (i, prompt, labels, view), answer in zip(batch, answers, strict=True):
                    chosen = answer["action"]
                    move = view["actions"][chosen]
                    decisions[i] = {**answer, "prompt": prompt, "action_label": labels[chosen],
                                    "move": move, "legal": dict(zip(labels, view["actions"], strict=True))}
                    if not view["combat"]:
                        active[i]["history"].append(f"floor {frames[i].floor}: {move}")
            actions = [None] * len(difficulties)
            for i, decision in decisions.items():
                state, frame = active[i], frames[i]
                state["rows"].append({"step": len(state["actions"]), "floor": frame.floor,
                                      "hp": frame.hp, **decision})
                state["actions"].append(decision["action"])
                actions[i] = decision["action"]
            if not active:
                break
            next_frames = engine.step(actions)
            progress = {}
            for i, state in active.items():
                frame = next_frames[i]
                state["rows"][-1].update(floor_after=frame.floor, hp_after=frame.hp)
                if frame.floor != frames[i].floor or len(state["actions"]) % 32 == 0:
                    progress[state["difficulty"]] = [frame.floor, frame.hp, len(state["actions"])]
            if progress:
                print(json.dumps({"mode": mode, "active": progress,
                                  "seconds": round(time.monotonic() - started, 1)}), flush=True)
            frames = next_frames


def main():
    if SEED in spec()["seeds"]:
        raise ValueError("The cross-character probe uses a fresh seed")
    game = rollout.game_setup()
    if sys.argv[1:] == ["--preflight"]:
        preflight(game)
        return
    config = json.loads((EXPERIMENT / "archive_metadata/MAINLINE.json").read_text(encoding="utf-8"))
    path = ROOT / config["adapter"]
    checkpoint = config["adapter_sha256"]
    if sha256(path) != checkpoint:
        raise ValueError("Adapter differs from the archived final checkpoint")
    rollout.chat = chat
    tokenizer, model = rollout.load_policy(path)
    tokens = rollout.label_tokens(tokenizer, rollout.action_labels(tokenizer))
    for mode in MODES:
        pending = [a for a in DIFFICULTIES if not completed_path(mode, a).is_file()]
        if pending:
            play(mode, pending, game, tokenizer, model, tokens, checkpoint)
    results = [json.loads(completed_path(mode, a).read_text(encoding="utf-8"))
               for mode in MODES for a in DIFFICULTIES]
    if not all(r["replay_verified"] and r["adapter"] == checkpoint and r["seed"] == SEED for r in results):
        raise RuntimeError("Unverified or mismatched probe outputs")
    save(WORK/"summary.json", {"seed": SEED, "checkpoint": checkpoint,
                              "games": [{k: v for k, v in r.items() if k != "actions"} for r in results]})


if __name__ == "__main__":
    main()
