"""Play A10 with reason-first generation and archive the exact text used for decisions."""
from collections import deque
import gzip
import json
import time

import torch

from build import DRAW, EffectRenderer, draw_notes, frame, rollout, rows
from train import MODE, EnemyRules, WORK, digest, paired

PROBES = ("Q4V0009", "Q4V0011")
FRESH = ("Q4R0100", "Q4R0101")
SOURCE = WORK / "run/adapter_14336.pt"
OUT = WORK / "a10_reason_20261201"
MAX_DECISIONS = 2000


@torch.inference_mode()
def generate(model, tok, prompts, choices, tokens):
    contexts = [paired.chat(tok, {"prompt": prompt}, MODE) for prompt in prompts]
    inputs = tok(contexts, padding=True, add_special_tokens=False, return_tensors="pt").to("cuda")
    outputs = model.generate(**inputs, do_sample=False, max_new_tokens=paired.LIMIT, use_cache=True,
                             pad_token_id=tok.pad_token_id, temperature=None, top_p=None, top_k=None)
    raw = tok.batch_decode(outputs[:, inputs.input_ids.shape[1]:], skip_special_tokens=True)
    parsed = [paired.inspect_response(text, legal, MODE) for text, legal in zip(raw, choices)]
    picked = [choices[i].index(label) if label is not None else None for i, (label, _) in enumerate(parsed)]
    invalid = [i for i, action in enumerate(picked) if action is None]
    if invalid:
        # Condition the legal-action repair on the already generated text.
        prefix = tok.encode("\nAction:", add_special_tokens=False)
        finished_inputs = [tok.encode(contexts[i], add_special_tokens=False)
                           + tok.encode(raw[i].rstrip(), add_special_tokens=False) + prefix for i in invalid]
        batch = tok.pad({"input_ids": finished_inputs}, padding=True, return_tensors="pt").to("cuda")
        hidden = model.model(**batch, use_cache=False).last_hidden_state[:, -1]
        logits = model.get_output_embeddings()(hidden)
        for index, scores in zip(invalid, logits):
            picked[index] = scores[[tokens[label] for label in choices[index]]].argmax().item()
    return list(zip(picked, raw, parsed))


def prompt_for(row, renderer, rules, state, legal):
    render = renderer.render(row)
    if render["combat"] and any(DRAW.search(info or "") for info in render["evidence"]):
        text, _ = draw_notes(row, renderer)
        if text:
            render["state"] += "\n" + text
    if not render["combat"]:
        state["deck"] = next((line for line in render["state"].splitlines() if line.startswith("Deck:")), state["deck"])
    prompt = rollout.render_prompt(render, legal, state["history"], state["deck"])
    phase = "combat" if render["combat"] else "macro"
    return rules.add({"phase": phase, "prompt": prompt})["prompt"], render


def initial_state(seed):
    return {"seed": seed, "actions": [], "history": deque(maxlen=6), "deck": "",
            "records": [], "repairs": 0, "generated": 0, "max_candidates": 0}


def finish(state, obs, status=None):
    actions = state["actions"]
    result = {"seed": state["seed"], **rollout.terminal(obs, len(actions) >= MAX_DECISIONS),
              "battles_won": obs.combats_won, "actions": actions, "generated": state["generated"],
              "repairs": state["repairs"], "max_candidates": state["max_candidates"]}
    if status:
        result.update(termination=status, replay_verified=False)
    else:
        try:
            rollout.verify(result)
            result["replay_verified"] = True
        except (ValueError, RuntimeError) as error:
            result.update(replay_verified=False, replay_error=str(error))
    rollout.save_jsonl(OUT/f"{state['seed']}.jsonl.gz", [result, *state["records"]])
    print(json.dumps({key:value for key,value in result.items() if key != "actions"}), flush=True)
    return result


def play(seeds, model, tokenizer, tokens, game):
    labels = tuple(tokens)
    states = {i:initial_state(seed) for i,seed in enumerate(seeds)}
    completed = []
    rules = EnemyRules()
    started = time.monotonic()
    with rollout.env.VecEnv(len(seeds), labels=True) as engine:
        renderer = EffectRenderer(rollout.make_renderer(engine, game), game)
        current = engine.reset_some({i:rollout.reset_spec(seed) for i,seed in enumerate(seeds)})
        while states:
            inputs = []
            moves = [None] * len(seeds)
            for i,state in list(states.items()):
                obs = current[i]
                if obs.done or obs.stuck or len(state["actions"]) >= MAX_DECISIONS:
                    completed.append(finish(state, obs))
                    del states[i]
                    continue
                state["max_candidates"] = max(state["max_candidates"],obs.num_actions)
                if not 0 < obs.num_actions <= len(labels):
                    completed.append(finish(state,obs,"candidate_error"))
                    del states[i]
                    continue
                row = frame(obs)
                legal = labels[:obs.num_actions]
                prompt, view = prompt_for(row,renderer,rules,state,legal)
                if len(view["actions"]) != obs.num_actions:
                    completed.append(finish(state,obs,"candidate_error"))
                    del states[i]
                    continue
                state["records"].append({"step":len(state["actions"]),"floor":obs.floor,"hp":obs.hp,
                                         "decision_type":row["d"],"turn":row["g"][7],"state":row,
                                         "legal":dict(zip(legal,view["actions"])),"prompt":prompt})
                if obs.num_actions > 1:
                    inputs.append((i,prompt,legal))
                else:
                    moves[i] = 0
                    state["records"][-1].update(generated_text=None, action_label=legal[0], repair=False)
            if inputs:
                answers = generate(model,tokenizer,[x[1] for x in inputs],[x[2] for x in inputs],tokens)
                for (i, _, legal),(move,body,(label,formatted)) in zip(inputs,answers):
                    moves[i] = move
                    state = states[i]
                    state["records"][-1].update(generated_text=body, action_label=legal[move],
                                                format_complete=formatted, repair=label is None)
                    state["generated"] += 1
                    state["repairs"] += label is None
            for i,state in states.items():
                index = moves[i]
                event = state["records"][-1]
                if index is None or not 0 <= index < len(event["legal"]):
                    raise RuntimeError(f"Invalid choice for {state['seed']}:{event['step']}")
                state["actions"].append(index)
                event["action"] = index
                if not event["state"]["g"][8]:
                    state["history"].append(f"floor {event['floor']}: {event['legal'][event['action_label']]}")
            if states:
                current = engine.step(moves)
                for i,state in states.items():
                    obs = current[i]
                    event = state["records"][-1]
                    event.update(hp_after=obs.hp, floor_after=obs.floor, battles_won=obs.combats_won)
                    if len(state["actions"]) % 10 == 0 or obs.floor != event["floor"] or obs.done:
                        print(json.dumps({"seed":state["seed"],"floor":obs.floor,"hp":obs.hp,
                                          "steps":len(state["actions"]),"repairs":state["repairs"],
                                          "seconds":round(time.monotonic()-started,1)}),flush=True)
            # Keep per-seed action text retrievable during the first wave even if the reservation ends.
            if any(len(state["actions"]) % 32 == 0 for state in states.values()):
                for state in states.values():
                    rollout.save_jsonl(OUT/f"{state['seed']}_partial.jsonl.gz",state["records"])
    return completed


def main():
    started = time.monotonic()
    seeds = PROBES + FRESH
    for split in ("train", "dev"):
        assert set(seeds).isdisjoint(r["seed"] for r in rows(WORK/"data"/f"{split}.jsonl.gz"))
    OUT.mkdir(exist_ok=True)
    finished = {}
    for seed in seeds:
        if (path := OUT/f"{seed}.jsonl.gz").is_file():
            with gzip.open(path,"rt",encoding="utf-8") as f:
                finished[seed] = json.loads(next(f))
    pending = [seed for seed in seeds if seed not in finished]
    if pending:
        game = rollout.game_setup()
        tokenizer, model = rollout.load_policy(SOURCE)
        tokens = rollout.label_tokens(tokenizer,rollout.action_labels(tokenizer))
        print(json.dumps({"seeds":pending,"checkpoint":digest(SOURCE),
                          "max_new_tokens":paired.LIMIT,"labels":len(tokens)}),flush=True)
        finished.update((r["seed"],r) for r in play(pending,model,tokenizer,tokens,game))
    result = {"game":"v0.111.1","ascension":10,"mode":MODE,"checkpoint":digest(SOURCE),
              "verification_seeds":PROBES,"unseen_seeds":FRESH,"runs":[finished[s] for s in seeds],
              "verified_wins":sum(r["win"] and r["replay_verified"] for r in finished.values()),
              "seconds":round(time.monotonic()-started,1)}
    paired.dump(OUT/"summary.json",result)


if __name__ == "__main__":
    main()
