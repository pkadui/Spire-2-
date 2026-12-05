"""Run a battle-only PPO pilot from a checkpoint selected by the online comparison."""

import argparse
import json
from pathlib import Path
import random
import shutil
import statistics
import sys

from eval_defect_online import combat_payload, game_vocabulary, load_reference
from prepare_defect import dump


ROOT = Path(__file__).resolve().parent
ENGINE = ROOT / "game-v0.111.0"


def gae(episode, gamma, trace_decay):
    """Compute returns on one completed episode, including the last action's terminal reward."""
    next_value = advantage = 0.0
    for transition in reversed(episode):
        continued = float(not transition["terminal"])
        value = transition["value"]
        delta = transition["reward"] + gamma * next_value * continued - value
        advantage = delta + gamma * trace_decay * continued * advantage
        transition.update(advantage=advantage, value_target=advantage + value)
        next_value = value


def train(args):
    sys.path[:0] = [str(ENGINE / "python"), str(ROOT / "NanoJev/scripts")]
    import torch
    from safetensors.torch import save_file
    from sts2env import env
    from sts2env.protocol import DecisionKind
    from sts2rl.actor import MODE_COMBAT, MODE_RUN
    from sts2rl.catalog import Catalog
    from sts2rl.curriculum import CombatCurriculum
    from sts2rl.greedy import merged_argmax
    from sts2rl.replay import describe
    from predict_toy_decisions import DecisionPredictor, prepare_examples
    from train_pipeline_decisions import pack_complete_questions

    verdict = json.loads(args.online.read_text(encoding="utf-8"))
    student_arms = {arm: verdict["arms"][arm] for arm in ("hard", "soft")}
    if any(arm.get("reference_mode") != MODE_RUN for arm in student_arms.values()):
        raise RuntimeError("PPO selection requires an online comparison using the teacher's full-run mode")
    if any(arm["complete_games"] != arm["seed_count"] for arm in student_arms.values()):
        raise RuntimeError("PPO expects a completed online comparison with matched full games")

    def performance(arm):
        return arm["run_win_rate"], arm["combat_win_rate"], -arm["mean_net_hp_loss"]

    selected = max(student_arms, key=lambda arm: performance(student_arms[arm]))
    checkpoint = ROOT / "runs" / f"main-{selected}"
    args.output.mkdir(parents=True, exist_ok=False)
    env.DOTNET = ROOT / "dotnet/dotnet"
    _, fixed = load_reference(ROOT / "teacher_v130978.pt", mode=MODE_COMBAT)
    engine = DecisionPredictor(checkpoint, disable_native_triton=True)
    actor = engine.model
    device = engine.device
    torch.manual_seed(args.seed)
    sampler = torch.Generator(device=device).manual_seed(args.seed)
    reorder = random.Random(args.seed)
    curriculum = CombatCurriculum(Catalog(), seed=args.seed)
    actor.backbone.requires_grad_(False)
    critic = torch.nn.Linear(actor.backbone.config.hidden_size, 1, device=device)
    torch.nn.init.zeros_(critic.weight)
    torch.nn.init.zeros_(critic.bias)
    parameters = [p for p in actor.parameters() if p.requires_grad] + list(critic.parameters())
    optimizer = torch.optim.AdamW(parameters, lr=args.learning_rate)

    def forward(examples):
        leaves = []
        hook = actor.norm.register_forward_hook(lambda _module, _inputs, result: leaves.append(result))
        try:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits, valid = actor(examples, engine.tokenizer.pad_token_id)
                leaf = leaves[0].masked_fill(~valid.unsqueeze(-1), 0)
                pooled = leaf.sum(dim=1) / valid.sum(dim=1, keepdim=True)
                value = critic(pooled).float().squeeze(-1)
        finally:
            hook.remove()
        return logits.float(), value

    def rollout(game, vocab, spec):
        obs = game.reset_combat(spec)
        start_hp = obs.hp
        episode, examples = [], []
        actor.eval()
        for decision in range(args.max_decisions):
            if obs.done or obs.stuck:
                break
            if obs.num_actions <= 0:
                raise RuntimeError(f"Engine provided no legal action for {spec['seed']}/{decision}")
            action = 0
            if obs.num_actions > 1 and obs.decision == DecisionKind.COMBAT:
                state, _ = combat_payload(obs, vocab, describe, f"{spec['seed']}-{decision}")
                example, = prepare_examples({"states": [state]}, engine.tokenizer, engine.limit)
                with torch.inference_mode():
                    logits, value = forward([example])
                    log_probs = logits[0].log_softmax(-1)
                    action = int(torch.multinomial(log_probs.exp(), 1, generator=sampler).item())
                episode.append({"state": state, "action": action, "old_log_probability": float(log_probs[action]),
                                "value": float(value.item()), "reward": 0.0, "terminal": False})
                examples.append(example)
            elif obs.num_actions > 1:
                action = merged_argmax(obs, fixed(obs))
            obs = game.step(action)
        won = obs.done and obs.victory and not obs.stuck
        if episode:
            episode[-1].update(reward=float(won), terminal=True)
            gae(episode, args.gamma, args.gae_lambda)
        return episode, examples, {"spec": spec, "won": won, "net_hp_loss": start_hp - obs.hp,
                                   "complete": obs.done and not obs.stuck}

    def update(transitions, examples):
        advantages = torch.tensor([row["advantage"] for row in transitions], device=device)
        advantages = (advantages - advantages.mean()) / (advantages.std(unbiased=False) + 1e-8)
        keyed = {id(example): i for i, example in enumerate(examples)}
        stats = []
        for _ in range(args.epochs):
            ordered = examples.copy()
            reorder.shuffle(ordered)
            for group in pack_complete_questions(ordered, args.microbatch, 16384):
                indices = [keyed[id(e)] for e in group]
                rows = [transitions[i] for i in indices]
                actions = torch.tensor([row["action"] for row in rows], device=device)
                old_logprobs = torch.tensor([row["old_log_probability"] for row in rows], device=device)
                returns = torch.tensor([row["value_target"] for row in rows], device=device)
                logits, value = forward(group)
                distribution = torch.distributions.Categorical(logits=logits)
                new_logprobs = distribution.log_prob(actions)
                ratio = (new_logprobs - old_logprobs).exp()
                adv = advantages[indices]
                actor_loss = -torch.minimum(ratio * adv, ratio.clamp(1 - args.clip, 1 + args.clip) * adv).mean()
                critic_loss = (value - returns).square().mean()
                loss = actor_loss + .5 * critic_loss - .01 * distribution.entropy().mean()
                if not torch.isfinite(loss):
                    raise RuntimeError("Nonfinite PPO objective")
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(parameters, 1.0, error_if_nonfinite=True)
                optimizer.step()
                stats.append({"decisions": len(group), "actor_loss": float(actor_loss.detach()),
                              "value_loss": float(critic_loss.detach()),
                              "approximate_kl": float(((ratio - 1) - (new_logprobs - old_logprobs)).detach().mean())})
        return stats

    updates = []
    with env.Sts2Env() as game, (args.output / "rollouts.jsonl").open("w", encoding="utf-8") as output:
        vocab = game_vocabulary(game.vocab(), ROOT / "replay_vocab.json", ENGINE / "engine/catalog/v0.111.0/catalog.json")
        for number in range(args.rollouts):
            transitions, examples, outcomes = [], [], []
            for _ in range(args.battles_per_rollout):
                spec = curriculum.sample(args.curriculum_progress)
                step_data, prepared, outcome = rollout(game, vocab, spec)
                outcomes.append(outcome)
                transitions.extend(step_data)
                examples.extend(prepared)
                output.write(json.dumps({**outcome, "rollout": number + 1, "transitions": step_data}, allow_nan=False) + "\n")
            output.flush()
            if not transitions:
                raise RuntimeError("PPO rollout has no student decisions")
            stats = update(transitions, examples)
            summary = {"rollout": number + 1, "battles": len(outcomes), "decisions": len(transitions),
                       "combat_win_rate": statistics.mean(row["won"] for row in outcomes),
                       "complete_battles": sum(row["complete"] for row in outcomes),
                       "mean_net_hp_loss": statistics.mean(row["net_hp_loss"] for row in outcomes),
                       "update_stats": stats}
            updates.append(summary)
            print(json.dumps({k: v for k, v in summary.items() if k != "update_stats"}), flush=True)

    save_file({key: value.detach().cpu().contiguous().clone() for key, value in actor.state_dict().items()}, args.output / "best.safetensors")
    save_file({key: value.detach().cpu().contiguous() for key, value in critic.state_dict().items()}, args.output / "value.safetensors")
    for directory in ("tokenizer", "backbone_config"):
        shutil.copytree(checkpoint / directory, args.output / directory)
    config = json.loads((checkpoint / "config.json").read_text(encoding="utf-8"))
    ppo_config = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    config.update(ppo={**ppo_config, "initial_checkpoint": str(checkpoint), "head_only": True,
                       "game_version": "v0.111.1", "reward": "battle victory = 1, other termination = 0"})
    dump(args.output / "config.json", config)
    dump(args.output / "summary.json", {"selected_arm": selected, "rollouts": updates})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--online", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--rollouts", type=int, default=4)
    parser.add_argument("--battles-per-rollout", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--microbatch", type=int, default=4)
    parser.add_argument("--max-decisions", type=int, default=400)
    parser.add_argument("--seed", type=int, default=317)
    parser.add_argument("--curriculum-progress", type=float, default=.3)
    parser.add_argument("--gamma", type=float, default=.99)
    parser.add_argument("--gae-lambda", type=float, default=.95)
    parser.add_argument("--clip", type=float, default=.2)
    parser.add_argument("--learning-rate", type=float, default=2e-5)
    args = parser.parse_args()
    if min(args.rollouts, args.battles_per_rollout, args.epochs, args.microbatch, args.max_decisions) < 1:
        parser.error("Training budgets must be positive")
    if not (0 <= args.gamma <= 1 and 0 <= args.gae_lambda <= 1 and 0 <= args.curriculum_progress <= 1
            and 0 < args.clip < 1 and args.learning_rate > 0):
        parser.error("Invalid PPO parameters")
    train(args)


if __name__ == "__main__":
    main()
