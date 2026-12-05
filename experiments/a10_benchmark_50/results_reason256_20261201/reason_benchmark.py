"""Generate a short reason, then score legal actions with that text in context."""
import argparse
from collections import deque
import json
import re
import statistics
import time

import numpy as np
import torch
from transformers import StoppingCriteriaList, StopStringCriteria

from run_benchmark import (CHECKPOINTS, MANIFEST_SHA, MAX_DECISIONS, ROOT, WORK,
                           complete, describe, paired_result, rollout, save, seed_result, sha256, spec)
from effect_data import EffectRenderer

DEFAULT_REASON_LIMIT = 64
ACTION_LINE = re.compile(r"(?mi)^[ \t]*(?:final[ \t]+)?action[ \t]*[:：]")


class ReasonDecoder:
    def __init__(self, model, tokenizer, tokens, reason_limit):
        self.model, self.tokenizer, self.tokens = model, tokenizer, tokens
        self.reason_limit = reason_limit
        self.reason_prefix = self.encode("Reason:")
        self.action_line = self.encode("\nAction:")
        self.direct_prefix = self.encode("Action:")
        self.stop = StoppingCriteriaList([StopStringCriteria(tokenizer, "\nAction:")])

    def encode(self, text):
        return self.tokenizer.encode(text, add_special_tokens=False)

    def padded(self, inputs):
        return self.tokenizer.pad({"input_ids": inputs}, padding=True, return_tensors="pt").to("cuda")

    @torch.inference_mode()
    def __call__(self, prompts, legal):
        tok = self.tokenizer
        contexts = [self.encode(rollout.chat(tok, p)) for p in prompts]
        start = self.padded([context + self.reason_prefix for context in contexts])
        out = self.model.generate(**start, do_sample=False, use_cache=True, max_new_tokens=self.reason_limit,
                                  stopping_criteria=self.stop, pad_token_id=tok.pad_token_id,
                                  temperature=None, top_p=None, top_k=None)
        ids = out[:, start.input_ids.shape[1]:].cpu().tolist()
        texts = tok.batch_decode(ids, skip_special_tokens=True)
        end_ids = self.model.generation_config.eos_token_id
        eos = {end_ids} if isinstance(end_ids, int) else set(end_ids or ())
        details = []
        score_inputs = []
        for context, fresh, text in zip(contexts, ids, texts, strict=True):
            stop = ACTION_LINE.search(text)
            reason = (text[:stop.start()] if stop else text).strip()
            if reason:
                prefix = "Reason: " + reason
                score_inputs.append(context + self.encode(prefix) + self.action_line)
            else:
                prefix = ""
                score_inputs.append(context + self.direct_prefix)
            n_tokens = next((i for i, token in enumerate(fresh) if token in eos), len(fresh))
            details.append({"generated_text": "Reason:" + text, "reason_used": prefix,
                            "generated_tokens": n_tokens, "hit_token_limit": n_tokens >= self.reason_limit and not stop})
        batch = self.padded(score_inputs)
        hidden = self.model.model(**batch, use_cache=False).last_hidden_state[:, -1]
        logits = self.model.get_output_embeddings()(hidden)
        for scores, labels, record in zip(logits, legal, details, strict=True):
            index = scores[[self.tokens[label] for label in labels]].argmax().item()
            record.update(action=index, action_label=labels[index])
        return details


def receive(engine):
    frames = {}
    while engine.pending:
        ready = engine.recv_ready(timeout=45)
        if not ready:
            raise TimeoutError("The game engine stopped responding during a move")
        frames.update(ready)
    return frames


def activate(engine, seeds, slots, active):
    for slot in slots:
        seed = next(seeds, None)
        if seed is None:
            break
        active[slot] = {"seed":seed,"deck":"","history":deque(maxlen=6),"rows":[],
                        "actions":[],"obs":None}
        engine.send(slot,{"op":"reset",**rollout.reset_spec(seed)})


def archive(directory, state, error=None):
    seed, actions, obs = state["seed"],state["actions"],state["obs"]
    record = {"seed":seed,"actions":actions}
    if obs is not None:
        record.update(rollout.terminal(obs, len(actions) >= MAX_DECISIONS),battles_won=obs.combats_won)
    if error:
        record.update(termination="evaluation_error",win=False,replay_verified=False,error=error)
    else:
        try:
            rollout.verify(record)
            record["replay_verified"] = True
        except (ValueError, RuntimeError, OSError) as failure:
            record.update(replay_verified=False,replay_error=str(failure))
    choices = [r for r in state["rows"] if "generated_text" in r]
    record.update(generated=len(choices),empty_reasons=sum(not r["reason_used"] for r in choices),
                  reason_token_limits=sum(r["hit_token_limit"] for r in choices))
    rollout.save_jsonl(directory / f"{seed}.jsonl.gz",[record,*state["rows"]])
    save(directory / f"{seed}.json", record)
    print(json.dumps({k:v for k,v in record.items() if k!="actions"}),flush=True)


def record_frame(state, frame):
    if state["rows"]:
        state["rows"][-1].update(hp_after=frame.hp,floor_after=frame.floor,battles_won=frame.combats_won)
    state["obs"] = frame


def play_game_pool(key,pending,parallel,decoder,game,directory):
    started = time.monotonic()
    labels = tuple(decoder.tokens)
    seeds = iter(pending)
    active = {}
    generated = 0
    total_moves = 0
    with rollout.env.VecEnv(min(parallel,len(pending)), labels=True) as engine:
        renderer = EffectRenderer(rollout.make_renderer(engine,game),game)
        activate(engine,seeds,range(len(engine)),active)
        while active:
            while engine.pending:
                freed = []
                for slot,frame in receive(engine).items():
                    state = active[slot]
                    if isinstance(frame,rollout.env.EngineError):
                        archive(directory,state,str(frame))
                    else:
                        record_frame(state,frame)
                        if not (frame.done or frame.stuck or len(state["actions"]) >= MAX_DECISIONS):
                            continue
                        archive(directory,state)
                    del active[slot]
                    freed.append(slot)
                activate(engine,seeds,freed,active)
            batch = []
            choices = {}
            freed = []
            for slot,state in list(active.items()):
                obs = state["obs"]
                count = obs.num_actions
                if count == 1:
                    choices[slot] = {"action":0}
                    continue
                if not 0 < count <= len(labels):
                    archive(directory,state,f"{count} candidates exceed supported range")
                    del active[slot]
                    freed.append(slot)
                    continue
                raw = rollout.describe(obs,0,np.zeros(count))
                view = renderer.render(raw)
                if len(view["actions"]) != count:
                    archive(directory,state,"Candidate rendering did not preserve engine action count")
                    del active[slot]
                    freed.append(slot)
                    continue
                if not view["combat"]:
                    state["deck"] = next((line for line in view["state"].splitlines() if line.startswith("Deck:")),state["deck"])
                legal = labels[:count]
                prompt = rollout.render_prompt(view,legal,state["history"],state["deck"])
                batch.append((slot, prompt, legal, view))
            if batch:
                answers = score_in_batches(decoder,[x[1] for x in batch],[x[2] for x in batch])
                for (slot,prompt,legal,view),reply in zip(batch,answers,strict=True):
                    state = active[slot]
                    move = view["actions"][reply["action"]]
                    if not view["combat"]:
                        state["history"].append(f"floor {state['obs'].floor}: {move}")
                    choices[slot] = {**reply,"prompt":prompt,"move":move,
                                     "legal":dict(zip(legal,view["actions"],strict=True))}
                if generated == 0:
                    rollout.save_jsonl(directory/"first_reasons.jsonl.gz",
                                       [{"seed":active[slot]["seed"],**event}
                                        for slot,event in choices.items() if "generated_text" in event])
            for slot,event in choices.items():
                state = active[slot]
                obs = state["obs"]
                state["rows"].append({"step":len(state["actions"]),"floor":obs.floor,"hp":obs.hp,**event})
                state["actions"].append(event["action"])
                engine.send_step(slot,event["action"])
            generated += len(batch)
            total_moves += len(choices)
            if total_moves >= 64 and total_moves % 64 < len(choices):
                print(json.dumps({"model":key,"choices_with_reason":generated,"engine_actions":total_moves,
                    "elapsed":round(time.monotonic()-started,1),
                    "active":[[s["seed"],s["obs"].floor,s["obs"].hp,len(s["actions"])] for s in active.values()]}),
                    flush=True)
            activate(engine,seeds,freed,active)


def score_in_batches(decoder,prompts,legal):
    try:
        return decoder(prompts,legal)
    except torch.OutOfMemoryError:
        if len(prompts) == 1:
            raise
    torch.cuda.empty_cache()
    midpoint=len(prompts)//2
    return score_in_batches(decoder,prompts[:midpoint],legal[:midpoint])+score_in_batches(decoder,prompts[midpoint:],legal[midpoint:])


def local_metrics(records):
    return {**describe(records),"generated":sum(r.get("generated",0) for r in records),
            "empty_reasons":sum(r.get("empty_reasons",0) for r in records),
            "reason_token_limits":sum(r.get("reason_token_limits",0) for r in records)}


def run_weight(key,seeds,parallel,direction,retries,reason_limit):
    source = ROOT/CHECKPOINTS[key]["path"]
    if sha256(source) != CHECKPOINTS[key]["sha256"]:
        raise ValueError(f"Checkpoint checksum mismatch for {key}")
    directory = direction/key
    directory.mkdir(exist_ok=True)
    records = [seed_result(directory,s) for s in seeds]
    pending = [r["seed"] for r in records if r["termination"]=="missing" or
               (retries and not complete(r) and r["termination"]!="limit")]
    start=time.monotonic()
    if pending:
        game = rollout.game_setup()
        tokenizer, model = rollout.load_policy(source)
        tokens = rollout.label_tokens(tokenizer,rollout.action_labels(tokenizer))
        decoder = ReasonDecoder(model,tokenizer,tokens,reason_limit)
        print(json.dumps({"model":key,"pending":len(pending),"parallel":parallel,"reason_tokens":reason_limit}),flush=True)
        play_game_pool(key,pending,parallel,decoder,game,directory)
        del decoder, model
        torch.cuda.empty_cache()
    records = [seed_result(directory,s) for s in seeds]
    report = {"name":CHECKPOINTS[key]["name"],"metrics":local_metrics(records),"runs":records,
              "seconds":round(time.monotonic()-start,1)}
    save(directory/"summary.json",report)
    return report


def against_direct(key,before,after):
    compare = paired_result(before,after)
    if not compare["n"]:
        return compare
    return {
        "name":CHECKPOINTS[key]["name"],"n":compare["n"],
        "mean_floor_delta_reason_minus_direct":compare["mean_floor_delta_tactical_minus_effects"],
        "mean_floor_delta_seed_bootstrap_95":compare["mean_floor_delta_seed_bootstrap_95"],
        "reason_deeper":compare["tactical14k_deeper"],"direct_deeper":compare["effects49k_deeper"],
        "same_floor":compare["same_floor"],"reason_only_wins":compare["tactical14k_only_wins"],
        "direct_only_wins":compare["effects49k_only_wins"],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parallel",type=int,default=16)
    parser.add_argument("--reason-token-limit",type=int,default=DEFAULT_REASON_LIMIT)
    parser.add_argument("--retry-incomplete",action="store_true")
    args = parser.parse_args()
    dataset = spec()
    seeds = dataset["seeds"]
    if not 1 <= args.parallel <= len(seeds):
        parser.error("Parallelism must be between 1 and 50")
    if args.reason_token_limit < 1:
        parser.error("The reason token limit must be positive")
    direct_dir = WORK/"results_direct_20261201"
    earlier=json.loads((direct_dir/"summary.json").read_text(encoding="utf-8"))
    if earlier["config"]["manifest_sha256"]!=MANIFEST_SHA or earlier["config"]["checkpoints"]!=CHECKPOINTS:
        raise ValueError("Cannot pair the new run with the direct decision benchmark")
    run_name = "reason" if args.reason_token_limit == DEFAULT_REASON_LIMIT else f"reason{args.reason_token_limit}"
    out = WORK/f"results_{run_name}_20261201"
    out.mkdir(exist_ok=True)
    config = {"dataset":dataset,"manifest_sha256":MANIFEST_SHA,"checkpoints":CHECKPOINTS,
              "decode":"generate_reason_then_score_legal_labels","reason_token_limit":args.reason_token_limit,
              "common_prompt":"shared effects renderer and direct benchmark chat template",
              "max_decisions":MAX_DECISIONS,"parallel":args.parallel}
    prior=out/"config.json"
    if prior.is_file() and json.loads(prior.read_text(encoding="utf-8"))!=config:
        raise ValueError("Output already contains another benchmark configuration")
    save(prior,config)
    started=time.monotonic()
    results={}
    comparisons={}
    for key in CHECKPOINTS:
        results[key]=run_weight(key,seeds,args.parallel,out,args.retry_incomplete,args.reason_token_limit)
        direct=[seed_result(direct_dir/key,s) for s in seeds]
        comparisons[key]=against_direct(key,direct,results[key]["runs"])
        save(out/"against_direct.json",comparisons)
    output={"config":config,"models":{k:r["metrics"] for k,r in results.items()},"against_direct":comparisons,
            "reason_pair":paired_result(results["effects49k"]["runs"],results["tactical14k"]["runs"]),
            "seconds":round(time.monotonic()-started,1)}
    save(out/"summary.json",output)
    print(json.dumps({"models":output["models"],"against_direct":comparisons}),flush=True)


if __name__=="__main__":
    main()
