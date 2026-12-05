"""Train a separate Qwen3-4B Reason PPO adapter on full Defect A10 rollouts."""

import argparse
from collections import deque
import json
from pathlib import Path
import random
import statistics
import sys
import time

import numpy as np
import torch
from transformers import AutoTokenizer

from policy import Policy

WORK = Path(__file__).resolve().parent
ROOT = WORK.parent
sys.path.insert(0, str(ROOT / "a10_benchmark_50"))
from run_benchmark import MAX_DECISIONS, rollout, save, sha256, spec
from effect_data import EffectRenderer
from ppo_combat import gae

MAINLINE = ROOT / "defect_qwen4b_action_opd40k_20261201/archive_metadata/MAINLINE.json"
MODEL_DIR = ROOT / "defect_qwen4b_lora_20261130_20k/model"


def log(event, **values):
    print(json.dumps({"event": event, **values}, allow_nan=False), flush=True)


def play(policy, game, seeds, parallel, directory, *, training):
    directory.mkdir(parents=True, exist_ok=True)
    completed, decisions = [], []
    labels = policy.labels
    for first in range(0, len(seeds), parallel):
        wave = seeds[first:first + parallel]
        started = time.monotonic()
        with rollout.env.VecEnv(len(wave), labels=True) as engine:
            renderer = EffectRenderer(rollout.make_renderer(engine, game), game)
            active = {i: {"seed": seed, "history": deque(maxlen=6), "deck": "", "actions": [],
                          "battle": None, "battles": [], "rows": []} for i, seed in enumerate(wave)}
            frames = engine.reset_some({i: rollout.reset_spec(seed) for i, seed in enumerate(wave)})
            tick = 0
            sampled = 0
            while active:
                moves = [None] * len(wave)
                combat, macro = [], []
                for i, state in list(active.items()):
                    obs = frames[i]
                    capped = len(state["actions"]) >= MAX_DECISIONS
                    update_battle(state, obs, training, capped)
                    if obs.done or obs.stuck or capped:
                        result = {"seed": state["seed"], **rollout.terminal(obs, capped),
                                  "battles_won": obs.combats_won, "actions": state["actions"],
                                  "battles": state["battles"], "seconds": round(time.monotonic() - started, 2)}
                        if not training:
                            rollout.verify(result)
                            result["replay_verified"] = True
                        if training:
                            decisions.extend(state["rows"])
                            rollout.save_jsonl(directory / f"{state['seed']}.jsonl.gz", [result, *state["rows"]])
                        save(directory / f"{state['seed']}.json", result)
                        completed.append(result)
                        del active[i]
                        log("game", training=training, seed=state["seed"], terminal=result["termination"],
                            floor=obs.floor, won=result["win"], battles=obs.combats_won,
                            decisions=len(state["rows"]))
                        continue
                    count = obs.num_actions
                    if count == 1:
                        moves[i] = 0
                        continue
                    if not 1 < count <= len(labels):
                        raise ValueError(f"{state['seed']}: unexpected candidate count {count}")
                    raw = rollout.describe(obs, 0, np.zeros(count))
                    view = renderer.render(raw)
                    if len(view["actions"]) != count or bool(state["battle"]) != bool(view["combat"]):
                        raise ValueError(f"{state['seed']}: frame and renderer disagree on candidates or battle")
                    if not view["combat"]:
                        state["deck"] = next((s for s in view["state"].splitlines() if s.startswith("Deck:")), state["deck"])
                    text = rollout.render_prompt(view, labels[:count], state["history"], state["deck"])
                    ids = policy.encode(rollout.chat(policy.tokenizer, text))
                    item = (i, ids, count, view["actions"])
                    (combat if view["combat"] else macro).append(item)
                if combat:
                    for start in range(0, len(combat), 8):
                        block = combat[start:start + 8]
                        rows = policy.reason([x[1] for x in block], [x[2] for x in block], sample=training)
                        if training and sampled == 0 and first == 0:
                            check_scores(policy, rows[0])
                        for (i, _, _, actions), row in zip(block, rows, strict=True):
                            moves[i] = row["action"]
                            if training:
                                state = active[i]
                                row.update(floor=frames[i].floor, step=len(state["actions"]),
                                           move=actions[row["action"]])
                                state["battle"]["rows"].append(row)
                        sampled += len(block)
                if macro:
                    actions = policy.macro([x[1] for x in macro], [x[2] for x in macro])
                    for (i, _, _, candidates), action in zip(macro, actions, strict=True):
                        moves[i] = action
                        active[i]["history"].append(f"floor {frames[i].floor}: {candidates[action]}")
                if not active:
                    break
                for i, state in active.items():
                    state["actions"].append(moves[i])
                frames = engine.step(moves)
                tick += 1
                if tick % 32 == 0:
                    log("rollout", training=training, games_active=len(active), engine_steps=tick,
                        reason_decisions=sampled, elapsed=round(time.monotonic() - started, 1))
    return completed, decisions


def update_battle(state, obs, training, capped):
    battle = state["battle"]
    if battle is not None:
        won = obs.combats_won > battle["wins_before"]
        if obs.stuck or capped:
            state["battle"] = None
        elif won or obs.done or not obs.in_combat or obs.floor != battle["floor"]:
            rows = battle.pop("rows")
            battle.update(won=won, hp_after=obs.hp, net_hp_loss=battle["hp_before"] - obs.hp)
            state["battles"].append(battle)
            if training and rows:
                for r in rows:
                    r.update(reward=0.0, terminal=False)
                rows[-1].update(reward=1.0 if won else -1.0, terminal=True)
                gae(rows, gamma=0.99, trace_decay=0.95)
                state["rows"].extend(rows)
            state["battle"] = None
    if obs.in_combat and not (obs.done or obs.stuck or capped) and state["battle"] is None:
        state["battle"] = {"floor": obs.floor, "hp_before": obs.hp,
                           "wins_before": obs.combats_won, "rows": []}


def surrogate(new, old, advantage):
    difference = (new - torch.as_tensor(old, device=new.device)).clamp(-20, 20)
    ratio = difference.exp()
    loss = -torch.minimum(ratio * advantage, ratio.clamp(0.8, 1.2) * advantage).mean()
    divergence = (ratio - 1 - difference).detach().mean()
    return loss, divergence


def check_scores(policy, row):
    with torch.no_grad():
        (reason, action, _), = policy.forward([row])
        _, reason_kl = surrogate(reason, row["old_reason"], 1.0)
        _, action_kl = surrogate(action, row["old_action"], 1.0)
    scores = (float(reason_kl), float(action_kl))
    if not np.isfinite(scores).all() or max(scores) > 0.035:
        raise ValueError(f"The first live sample failed to reproduce its rollout probabilities: {scores}")
    log("live_sample", reason_tokens=len(row["reason_ids"]), legal=row["legal"], action=row["action"],
        reason_kl=scores[0], action_kl=scores[1])


def update(policy, optimizer, parameters, rows, iteration, *, microbatch, batch_size):
    advantages = np.array([r["advantage"] for r in rows], dtype=np.float32)
    if len(rows) < batch_size or not np.isfinite(advantages).all() or advantages.std() < 1e-6:
        raise ValueError("Insufficient completed, varied combat transitions for PPO")
    for row, value in zip(rows, (advantages - advantages.mean()) / advantages.std(), strict=True):
        row["normalized_advantage"] = float(value)
    ordered = sorted(rows, key=lambda row: len(row["ids"]))
    groups = [ordered[i:i + microbatch] for i in range(0, len(ordered), microbatch)]
    random.Random(6181 + iteration).shuffle(groups)
    group_count = batch_size // microbatch
    model = policy.model
    model.train()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    steps, losses, diagnostics = 0, [], {}
    stopped_by_kl = False
    for n in range(0, len(groups), group_count):
        batch = groups[n:n + group_count]
        n_rows = sum(map(len, batch))
        optimizer.zero_grad(set_to_none=True)
        totals = torch.zeros(5, device="cuda")
        for group in batch:
            terms = []
            for row, (reason, action, value) in zip(group, policy.forward(group), strict=True):
                advantage = row["normalized_advantage"]
                r_loss, r_kl = surrogate(reason, row["old_reason"], advantage)
                a_loss, a_kl = surrogate(action, row["old_action"], advantage)
                value_loss = (value - row["value_target"]).square()
                if n == 0 and not diagnostics and abs(advantage) > 1e-6:
                    for key, term in (("reason", r_loss), ("action", a_loss)):
                        gradient, = torch.autograd.grad(term, parameters[-1], retain_graph=True)
                        norm = float(gradient.norm())
                        if not np.isfinite(norm) or norm <= 0:
                            raise RuntimeError(f"{key} PPO loss did not reach the LoRA")
                        diagnostics[key + "_lora_gradient"] = norm
                    diagnostics.update(first_reason_kl=float(r_kl), first_action_kl=float(a_kl))
                    log("gradient_check", update=iteration, **diagnostics)
                terms.append((r_loss + a_loss) / 2 + 0.5 * value_loss)
                totals += torch.stack((r_loss.detach(), a_loss.detach(), value_loss.detach(), r_kl, a_kl))
            (torch.stack(terms).sum() / n_rows).backward()
        averages = (totals / n_rows).tolist()
        if not np.isfinite(averages).all():
            raise FloatingPointError("Non-finite PPO loss")
        if max(averages[3:]) > 0.035:
            if steps == 0:
                raise ValueError(f"The stored on-policy log probabilities did not reproduce: {averages[3:]}")
            log("ppo_kl_stop", update=iteration, reason_kl=averages[3], action_kl=averages[4], steps=steps)
            stopped_by_kl = True
            optimizer.zero_grad(set_to_none=True)
            break
        torch.nn.utils.clip_grad_norm_(parameters + list(policy.critic.parameters()), 1.0, error_if_nonfinite=True)
        optimizer.step()
        steps += 1
        losses.append(averages)
        if steps == 1 or steps % 10 == 0:
            log("optimizer", update=iteration, step=steps, reason_kl=averages[3], action_kl=averages[4])
    model.gradient_checkpointing_disable()
    model.eval()
    optimizer.zero_grad(set_to_none=True)
    return {"optimizer_steps": steps, "stopped_by_kl": stopped_by_kl, **diagnostics,
            **dict(zip(("reason_loss", "action_loss", "value_loss", "reason_kl", "action_kl"),
                       map(statistics.mean, zip(*losses, strict=True)), strict=True))}


def report(games):
    battles = [b for game in games for b in game["battles"]]
    return {"games": len(games), "completed": sum(g["termination"] == "done" for g in games),
            "wins": sum(g["win"] for g in games), "mean_floor": statistics.mean(g["floor"] for g in games),
            "max_floor": max(g["floor"] for g in games), "battles": len(battles),
            "battle_win_rate": statistics.mean(b["won"] for b in battles),
            "mean_net_hp_loss": statistics.mean(b["net_hp_loss"] for b in battles)}


def save_pt(path, payload):
    partial = path.with_suffix(".tmp")
    torch.save(payload, partial)
    partial.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rounds", type=int, default=8)
    parser.add_argument("--games", type=int, default=16)
    parser.add_argument("--parallel", type=int, default=16)
    parser.add_argument("--reason-tokens", type=int, default=256)
    parser.add_argument("--microbatch", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--eval-only", action="store_true")
    args = parser.parse_args()
    eval_only = vars(args).pop("eval_only")
    if min(vars(args).values()) <= 0 or args.batch_size % args.microbatch:
        parser.error("Use positive sizes and an integral number of microbatches")

    source = json.loads(MAINLINE.read_text(encoding="utf-8"))
    initial = ROOT / source["adapter"]
    if sha256(initial) != source["adapter_sha256"]:
        raise ValueError("Action40K source adapter has changed")
    seeds = [f"RPPO{i:04d}" for i in range(args.rounds * args.games)]
    held_out = spec()["seeds"]
    if set(seeds) & set(held_out):
        raise ValueError("Training overlaps the fixed test set")
    config = {**vars(args), "source_sha256": source["adapter_sha256"], "version": "v0.111.1",
              "character": "DEFECT", "ascension": 10, "seed": 6181, "lr": 1e-6, "critic_lr": 1e-4,
              "gamma": 0.99, "gae_lambda": 0.95, "clip": 0.2, "epochs": 1,
              "reward": {"win_combat": 1, "lose_combat": -1}, "train_seeds": seeds, "test_seeds": held_out}
    out = WORK / "output"
    out.mkdir(exist_ok=True)
    path = out / "config.json"
    if path.exists() and config != json.loads(path.read_text(encoding="utf-8")):
        raise ValueError("Existing output belongs to a different configuration")
    if eval_only and not path.is_file():
        raise ValueError("Evaluation requires the original run configuration")
    if not eval_only:
        save(path, config)
    game = rollout.game_setup()
    rollout.configure_cuda()
    torch.manual_seed(config["seed"])
    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR, local_files_only=True, padding_side="left")
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokens = rollout.label_tokens(tokenizer, rollout.action_labels(tokenizer))
    rank = torch.load(initial, map_location="cpu", weights_only=True, mmap=True)["rank"]
    model = rollout.load_adapter(rollout.new_model(), initial, training=True, rank=rank).eval()
    if model.config.attention_dropout != 0:
        raise ValueError("PPO expects deterministic model scoring with dropout disabled")
    policy = Policy(model, tokenizer, tokens, args.reason_tokens)
    trainable = {n: p for n, p in model.named_parameters() if p.requires_grad}
    parameters = list(trainable.values())
    optimizer = torch.optim.AdamW([{"params": parameters, "lr": config["lr"]},
                                   {"params": policy.critic.parameters(), "lr": config["critic_lr"]}],
                                  weight_decay=0.0)
    history = []
    resume = out / "resume.pt"
    if resume.is_file():
        state = torch.load(resume, map_location="cpu", weights_only=True)
        with torch.no_grad():
            for name, tensor in state["adapter"]["parameters"].items():
                trainable[name].copy_(tensor)
        policy.critic.load_state_dict(state["critic"])
        optimizer.load_state_dict(state["optimizer"])
        history = state["history"]
        del state
    if eval_only and len(history) != args.rounds:
        raise ValueError("Evaluation requires the completed training checkpoint")
    log("ready", gpu=torch.cuda.get_device_name(), games=len(seeds), parallel=args.parallel,
        completed_updates=len(history), reason_tokens=args.reason_tokens)
    for iteration in range(len(history), args.rounds):
        round_number = iteration + 1
        started = time.monotonic()
        torch.manual_seed(config["seed"] + iteration)
        log("round", update=round_number)
        games, rows = play(policy, game, seeds[iteration * args.games:round_number * args.games],
                           args.parallel, out / f"round{round_number:02d}", training=True)
        log("collected", update=round_number, decisions=len(rows), **report(games))
        stats = update(policy, optimizer, parameters, rows, round_number,
                       microbatch=args.microbatch, batch_size=args.batch_size)
        metrics = {"update": round_number, "reason_decisions": len(rows),
                   "sampled_reason_tokens": sum(len(r["reason_ids"]) for r in rows),
                   "reason_capped": sum(r["capped"] for r in rows),
                   "seconds": round(time.monotonic() - started, 1),
                   "peak_gpu_gib": round(torch.cuda.max_memory_allocated() / 2**30, 2), **report(games), **stats}
        history.append(metrics)
        adapter = {"rank": rank, "model": source["base_model"], "revision": source["base_revision"],
                   "parameters": {n: p.detach().cpu() for n, p in trainable.items()}}
        save_pt(resume, {"adapter": adapter, "critic": policy.critic.state_dict(),
                         "optimizer": optimizer.state_dict(), "history": history})
        save_pt(out / f"adapter_{round_number:02d}.pt", adapter)
        save(out / "training.json", history)
        log("trained", **metrics)
    if sha256(initial) != source["adapter_sha256"]:
        raise ValueError("Frozen Action40K adapter failed the post-training hash check")
    # Repair the final export if interrupted immediately after writing the resume checkpoint.
    final = out / f"adapter_{args.rounds:02d}.pt"
    if eval_only and not final.is_file():
        raise ValueError("Missing final adapter for evaluation")
    if not final.is_file():
        save_pt(final, torch.load(resume, map_location="cpu", weights_only=True)["adapter"])
    if not eval_only:
        save(out / "training.json", history)
    tuned = {n: p.detach().clone() for n, p in trainable.items()}
    arms = {"reason_ppo": tuned,
            "action40k_reason": {"model." + n: p for n, p in policy.reference.items()}}
    records = {name: {} for name in arms}
    for start in range(0, len(held_out), args.parallel):
        wave = held_out[start:start + args.parallel]
        for name, weights in arms.items():
            directory = out / "eval" / name
            pending = []
            for seed in wave:
                path = directory / f"{seed}.json"
                if path.is_file():
                    row = json.loads(path.read_text(encoding="utf-8"))
                    if row["seed"] != seed:
                        raise ValueError(f"Mismatched seed in {path}")
                    if row["termination"] == "done" and row.get("replay_verified"):
                        records[name][seed] = row
                        continue
                pending.append(seed)
            if not pending:
                continue
            log("evaluation", policy=name, wave_start=start, pending=len(pending))
            with torch.no_grad():
                for weight_name, tensor in weights.items():
                    trainable[weight_name].copy_(tensor)
            games, _ = play(policy, game, pending, args.parallel, directory, training=False)
            for row in games:
                if row["termination"] != "done" or not row.get("replay_verified"):
                    raise ValueError(f"Incomplete fixed-seed evaluation for {name}/{row['seed']}")
                records[name][row["seed"]] = row
    results = {}
    for name in arms:
        games = [records[name][seed] for seed in held_out]
        results[name] = {**report(games), "runs": [{k: v for k, v in g.items() if k not in ("actions", "battles")}
                                                  for g in games]}
        save(out / "eval" / name / "summary.json", results[name])
    baseline, ppo = results["action40k_reason"], results["reason_ppo"]
    delta = [records["reason_ppo"][seed]["floor"] - records["action40k_reason"][seed]["floor"] for seed in held_out]
    save(out / "summary.json", {"config": config, "training": history, "evaluation": results,
                               "paired": {"mean_floor_delta": statistics.mean(delta),
                                          "deeper": sum(x > 0 for x in delta), "tied": sum(x == 0 for x in delta),
                                          "shallower": sum(x < 0 for x in delta)}})
    log("complete", mean_floor_delta=statistics.mean(delta), baseline_wins=baseline["wins"], ppo_wins=ppo["wins"])


if __name__ == "__main__":
    main()
