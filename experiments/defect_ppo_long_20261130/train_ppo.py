"""Continue the OPD policy with full-game PPO on the original Defect A10 engine."""

import argparse
from collections import Counter
import json
import os
from pathlib import Path
import random
import statistics
import sys
import time

import numpy as np
import torch
from torch import nn

WORK = Path(__file__).resolve().parent
ROOT = WORK.parent
sys.path.insert(0, str(ROOT / "defect_clear_20261128"))
from clear_runs import (ENGINE, Encoder, Renderer, configure_cuda, describe, env,
                        game_vocabulary, make_model, record_battle, reset_spec)
from ppo_combat import gae
from transfer_policy import microbatches, training_batches

DEVICE = "cuda"


class ActorCritic(nn.Module):
    def __init__(self, actor):
        super().__init__()
        self.actor = actor
        width = actor.backbone.config.hidden_size
        self.critics = nn.ModuleList(nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 128),
                                                   nn.Tanh(), nn.Linear(128, 1)) for _ in range(2))
        for head in self.critics:
            nn.init.zeros_(head[-1].weight)
            nn.init.zeros_(head[-1].bias)

    def forward(self, ids, attention, positions, combat, legal, prefix_end):
        h = self.actor.backbone(input_ids=ids, attention_mask=attention, use_cache=False).last_hidden_state
        candidates = h.gather(1, positions.unsqueeze(-1).expand(-1, -1, h.shape[-1]))
        logits = torch.where(combat[:, None], self.actor.combat(candidates).squeeze(-1),
                             self.actor.macro(candidates).squeeze(-1))
        # Fit the new critic on the shared representation without steering the actor backbone.
        state = h[torch.arange(len(ids), device=ids.device), prefix_end].detach()
        value = torch.where(combat, self.critics[0](state).squeeze(-1), self.critics[1](state).squeeze(-1))
        return logits.float().masked_fill(~legal, torch.finfo(torch.float32).min), value.float()


def pack(rows):
    width = max(r["length"] for r in rows)
    choices = max(len(r["positions"]) for r in rows)
    ids = torch.zeros((len(rows), width), dtype=torch.long)
    mask = torch.zeros_like(ids, dtype=torch.bool)
    positions = torch.zeros((len(rows), choices), dtype=torch.long)
    legal = torch.zeros_like(positions, dtype=torch.bool)
    for i, r in enumerate(rows):
        ids[i, :r["length"]] = torch.tensor(r["tokens"])
        mask[i, :r["length"]] = True
        positions[i, :len(r["positions"])] = torch.tensor(r["positions"])
        legal[i, :len(r["positions"])] = True
    combat = torch.tensor([r["combat"] for r in rows], dtype=torch.bool)
    prefix_end = torch.tensor([r["prefix_end"] for r in rows], dtype=torch.long)
    return tuple(t.to(DEVICE) for t in (ids, mask, positions, combat, legal, prefix_end))


def encode(encoder, renderer, frames, rng):
    views = [describe(obs, 0, np.zeros(obs.num_actions, dtype=np.float32)) for obs in frames]
    rows = encoder.encode([renderer.render(view) for view in views])
    packed = []
    for i, row in enumerate(rows):
        if len(row["paths"]) != frames[i].num_actions:
            raise ValueError("Text and engine candidates are misaligned")
        order = list(range(len(row["paths"])))
        rng.shuffle(order)
        tokens = row["prefix"].copy()
        positions = []
        for j in order:
            tokens.extend(row["paths"][j])
            positions.append(len(tokens) - 1)
        packed.append({"tokens": tokens, "positions": positions, "order": order,
                       "length": len(tokens), "prefix_end": len(row["prefix"]) - 1,
                       "combat": row["combat"], "batch_key": len(tokens)})
    return packed


def forward(model, inputs):
    with torch.autocast("cuda", dtype=torch.bfloat16):
        return model(*inputs)


@torch.no_grad()
def sample(model, rows, generator, args, verify):
    selected = []
    for group in microbatches(rows, 8192, 16):
        inputs = pack(group)
        logits, values = forward(model, inputs)
        if verify:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                expected = model.actor(*inputs[:-1])
            torch.testing.assert_close(logits, expected, rtol=0, atol=0)
            verify = False
        logp = (logits / args.temperature).log_softmax(-1)
        actions = torch.multinomial(logp.exp(), 1, generator=generator)
        chosen_logp = logp.gather(1, actions).squeeze(1)
        selected.extend(zip(actions.squeeze(1).tolist(), values.tolist(), chosen_logp.tolist()))
    return selected


def run_reward(previous, following):
    floor = 0.02 * max(0, following.floor - previous.floor)
    act = 0.5 * sum(previous.act < milestone <= following.act for milestone in (1, 2))
    clear = 4.0 if following.done and following.victory and not following.stuck else 0.0
    return floor + act + clear


def finish_episode(rows, args):
    rows[-1]["terminal"] = True
    gae(rows, 1.0, args.gae_lambda)
    indices = [i for i, row in enumerate(rows) if not row["combat"]]
    macro = []
    # Each macro action receives the accumulated rewards until the next macro decision.
    for i, end in zip(indices, indices[1:] + [len(rows)]):
        macro.append({**rows[i], "reward": sum(row["reward"] for row in rows[i:end]), "terminal": end == len(rows)})
    gae(macro, 1.0, args.gae_lambda)
    for i, row in zip(indices, macro):
        rows[i].update(advantage=row["advantage"], value_target=row["value_target"])


def rollout(model, encoder, renderer, engine, args, iteration):
    canonical = random.Random(args.seed + iteration)
    sampler = torch.Generator(device=DEVICE).manual_seed(args.seed + 100003 + iteration)
    samples, outcomes = [], []
    model.eval()
    verify = iteration == 1
    for start in range(0, args.episodes, len(engine)):
        active = {i: {"seed": f"{args.seed_prefix}{(iteration-1)*args.episodes+start+i:05d}",
                      "active_battle": None, "battles": [], "transitions": []}
                  for i in range(min(len(engine), args.episodes - start))}
        frames = engine.reset_some({i: reset_spec(r["seed"]) for i, r in active.items()})
        for tick in range(args.max_decisions + 1):
            for i, obs in frames.items():
                run = active[i]
                record_battle(run, obs)
                if obs.done or obs.stuck or tick == args.max_decisions:
                    status = "stuck" if obs.stuck else "done" if obs.done else "limit"
                    rows = run["transitions"]
                    outcomes.append({"seed": run["seed"], "win": bool(obs.victory and status == "done"),
                                     "floor": obs.floor, "termination": status, "choices": len(rows),
                                     "reward": sum(row["reward"] for row in rows),
                                     "battles": run["battles"]})
                    if status == "done" and rows:
                        finish_episode(rows, args)
                        samples.extend(rows)
                    del active[i]
                elif obs.num_actions < 1:
                    raise ValueError(f"No legal actions for {run['seed']}")
            if not active:
                break
            slots = [i for i in active if frames[i].num_actions > 1]
            actions = [None] * len(engine)
            for i in active:
                actions[i] = 0
            if slots:
                rows = encode(encoder, renderer, [frames[i] for i in slots], canonical)
                scores = sample(model, rows, sampler, args, verify)
                verify = False
                for i, row, (action, value, logp) in zip(slots, rows, scores):
                    if not row["order"] or not np.isfinite([value, logp]).all():
                        raise RuntimeError("Nonfinite rollout head or invalid candidate set")
                    actions[i] = row["order"][action]
                    row.update(action=action, value=value, old_logp=logp, reward=0.0, terminal=False)
                    active[i]["transitions"].append(row)
            following = engine.step(actions)
            for i, run in active.items():
                if run["transitions"]:
                    run["transitions"][-1]["reward"] += run_reward(frames[i], following[i])
            frames = {i: following[i] for i in active}
    if sum(o["termination"] != "done" for o in outcomes) > max(1, args.episodes // 10):
        raise RuntimeError(f"Too many incomplete games: {Counter(o['termination'] for o in outcomes)}")
    return samples, outcomes


def ppo_update(model, optimizer, rows, args, iteration):
    rng = random.Random(args.seed + 37717 + iteration)
    if args.smoke:
        rows = rng.sample(rows, min(256, len(rows)))
    for combat in (False, True):
        phase = [r for r in rows if r["combat"] == combat]
        if len(phase) < 2:
            raise ValueError("Both heads need valid rollout samples")
        advantage = np.array([r["advantage"] for r in phase], dtype=np.float32)
        normalized = (advantage - advantage.mean()) / max(1e-6, float(advantage.std()))
        for row, v in zip(phase, normalized):
            row["normalized_advantage"] = float(v)
    # The actor has no dropout in this checkpoint. Keep inference and update forward modes equal.
    model.eval()
    stats = []
    for _ in range(args.epochs):
        for batch in training_batches(rows, rng, args.batch):
            optimizer.zero_grad(set_to_none=True)
            total = torch.zeros(5, device=DEVICE)
            for group in microbatches(batch, args.max_tokens, args.microbatch):
                inputs = pack(group)
                logits, value = forward(model, inputs)
                lp = (logits / args.temperature).log_softmax(-1)
                index = torch.tensor([r["action"] for r in group], device=DEVICE)
                old, adv, returns = (torch.tensor([r[k] for r in group], device=DEVICE)
                                     for k in ("old_logp", "normalized_advantage", "value_target"))
                log_ratio = (lp.gather(1, index[:, None]).squeeze(1) - old).clamp(-20, 20)
                ratio = log_ratio.exp()
                clipped = ratio.clamp(1 - args.clip, 1 + args.clip)
                actor = -torch.minimum(ratio * adv, clipped * adv).sum()
                critic = nn.functional.smooth_l1_loss(value, returns, reduction="sum")
                entropy = -(lp.exp() * lp.masked_fill(~inputs[4], 0)).sum()
                ((actor + 0.5 * critic - 0.003 * entropy) / len(batch)).backward()
                with torch.no_grad():
                    total += torch.stack((actor, critic, entropy, (ratio - 1 - log_ratio).sum(),
                                          ((ratio - 1).abs() > args.clip).float().sum()))
            values = (total / len(batch)).tolist()
            if not np.isfinite(values).all():
                raise RuntimeError("Nonfinite PPO metrics")
            if not stats and values[3] > 0.002:
                raise RuntimeError(f"Initial PPO ratio differs from collection policy: approx KL {values[3]}")
            if len(stats) >= 2 and values[3] > 2 * args.target_kl:
                optimizer.zero_grad(set_to_none=True)
                return stats, True
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            stats.append((len(batch), *values))
    return stats, False


def save_atomic(value, path):
    temporary = path.with_suffix(".tmp")
    torch.save(value, temporary)
    temporary.replace(path)


def load_initial(path):
    weights = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    if weights["kind"] != "pretrained" or weights["rules"]:
        raise ValueError("This run expects the final compact OPD policy")
    actor = make_model(ROOT / "qwen3-0.6b", weights["kind"])
    actor.load_state_dict(weights["state"], strict=True)
    metadata = {k: weights[k] for k in ("kind", "rules", "max_prefix")}
    metadata["rules_format"] = weights.get("rules_format", "standard")
    return actor, metadata


def train(args):
    game = WORK / "game"
    version = json.loads((game / "release_info.json").read_text(encoding="utf-8"))["version"]
    if version != "v0.111.1":
        raise RuntimeError(f"Unexpected game version: {version}")
    os.environ["STS2_GAME_DIR"] = str(game)
    env.DOTNET = ROOT / "dotnet/dotnet"
    configure_cuda()
    torch.manual_seed(args.seed)
    actor, metadata = load_initial(args.initial)
    model = ActorCritic(actor).cuda()
    encoder = Encoder(ROOT / "qwen3-0.6b", rules=metadata["rules"], max_prefix=metadata["max_prefix"])
    optimizer = torch.optim.AdamW([
        {"params": actor.backbone.parameters(), "lr": args.backbone_lr},
        {"params": [*actor.combat.parameters(), *actor.macro.parameters()], "lr": args.head_lr},
        {"params": model.critics.parameters(), "lr": args.value_lr},
    ], fused=True)
    args.output.mkdir(parents=True, exist_ok=True)
    config = {k: str(v.resolve()) if isinstance(v, Path) else v for k, v in vars(args).items()}
    config.update(game_version=version, character="DEFECT", ascension=10, gamma=1.0,
                  reward={"floor": 0.02, "first_two_bosses": 0.5, "clear": 4.0})
    resume = args.output / "resume.pt"
    history = []
    if resume.is_file():
        saved = torch.load(resume, map_location="cpu", weights_only=True, mmap=True)
        if saved["config"] != config:
            raise ValueError("Resume config differs from the existing experiment")
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        history = saved["history"]
        del saved
    else:
        print(json.dumps(config), flush=True)
    torch.cuda.reset_peak_memory_stats()
    with env.VecEnv(min(args.parallel, args.episodes), labels=True) as engine:
        keys = engine.envs[0].vocab()
        renderer = Renderer(game_vocabulary(keys, ROOT / "replay_vocab.json", ENGINE / "engine/catalog/v0.111.0/catalog.json"),
                            game / "res/localization/eng")
        for number in range(len(history) + 1, args.updates + 1):
            t = time.perf_counter()
            rows, games = rollout(model, encoder, renderer, engine, args, number)
            collection = time.perf_counter() - t
            print(json.dumps({"update": number, "collected": len(rows), "games": len(games),
                              "rollout_seconds": round(collection, 2)}), flush=True)
            stats, stopped = ppo_update(model, optimizer, rows, args, number)
            phase_counts = Counter("combat" if r["combat"] else "macro" for r in rows)
            note = {"update": number, "decisions": len(rows), "choices_by_phase": dict(phase_counts),
                    "games": len(games), "wins": sum(r["win"] for r in games),
                    "mean_floor": statistics.mean(r["floor"] for r in games),
                    "mean_reward": statistics.mean(r["reward"] for r in games),
                    "terminations": dict(Counter(r["termination"] for r in games)),
                    "optim_steps": len(stats), "train_examples": sum(x[0] for x in stats),
                    "actor_loss": statistics.mean(x[1] for x in stats), "value_loss": statistics.mean(x[2] for x in stats),
                    "entropy": statistics.mean(x[3] for x in stats), "approx_kl": statistics.mean(x[4] for x in stats),
                    "clip_fraction": statistics.mean(x[5] for x in stats), "kl_stopped": stopped,
                    "rollout_seconds": round(collection, 2), "train_seconds": round(time.perf_counter() - t - collection, 2),
                    "peak_allocated_gib": round(torch.cuda.max_memory_allocated() / 2**30, 3)}
            history.append(note)
            print(json.dumps(note, allow_nan=False), flush=True)
            if args.smoke or number % 8 == 0 or number == args.updates:
                snapshot = {**metadata, "state": {k: v.detach().to(device="cpu", dtype=torch.bfloat16)
                                                  for k, v in actor.state_dict().items()},
                            "critic": {k: v.detach().cpu() for k, v in model.critics.state_dict().items()},
                            "ppo_updates": number, "initial_checkpoint": config["initial"]}
                save_atomic(snapshot, args.output / f"update{number:03d}.pt")
                del snapshot
            if not args.smoke and (number % 4 == 0 or number == args.updates):
                save_atomic({"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                             "history": history, "config": config}, resume)
    summary = args.output / "summary.json"
    temporary = summary.with_suffix(".tmp")
    temporary.write_text(json.dumps({"config": config, "updates": history}, indent=2, allow_nan=False) + "\n",
                         encoding="utf-8")
    temporary.replace(summary)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--initial", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--updates", type=int, default=24)
    p.add_argument("--episodes", type=int, default=32)
    p.add_argument("--parallel", type=int, default=16)
    p.add_argument("--max-decisions", type=int, default=3000)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--microbatch", type=int, default=4)
    p.add_argument("--max-tokens", type=int, default=3584)
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--temperature", type=float, default=0.85)
    p.add_argument("--gae-lambda", type=float, default=0.95)
    p.add_argument("--clip", type=float, default=0.2)
    p.add_argument("--target-kl", type=float, default=0.015)
    p.add_argument("--backbone-lr", type=float, default=1.5e-6)
    p.add_argument("--head-lr", type=float, default=4e-5)
    p.add_argument("--value-lr", type=float, default=3e-4)
    p.add_argument("--seed", type=int, default=61130)
    p.add_argument("--seed-prefix", default="PPT")
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()
    if (min(args.updates, args.episodes, args.parallel, args.max_decisions, args.epochs, args.batch,
            args.microbatch, args.max_tokens, args.temperature, args.target_kl,
            args.backbone_lr, args.head_lr, args.value_lr) <= 0 or not (0 <= args.gae_lambda <= 1 and 0 < args.clip < 1)
            or args.seed_prefix != ("PPS" if args.smoke else "PPT")):
        p.error("Invalid PPO parameters or seed family")
    train(args)


if __name__ == "__main__":
    main()
