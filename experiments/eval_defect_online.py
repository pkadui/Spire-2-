"""Run the AlphaDefect headless game with fixed non-combat decisions and an optional NanoJev policy."""

import argparse
from collections import Counter
import gzip
import hashlib
import json
import os
from pathlib import Path
import statistics
import sys

import numpy as np

from prepare_defect import ACTIONS, INSTRUCTIONS, dump, render_action, render_state


REFERENCE_CHECKPOINTS = {
    "4983a9cc089a8c21893d4ceb9449587e316a2fad21d7167f36b62ca564f74703": "AlphaDefect v130978",
    "f51545673c578e0d2970a3cf1fd5cb47fd894bc4bbbdcfe962c2b472828ac44e": "AlphaDefect student_e_v165018",
}


def load_reference(path, *, mode):
    import torch
    from sts2rl.features import Ragged, collate_ragged
    from sts2rl.model import ModelConfig, PolicyValueNet, load_state

    with path.open("rb") as handle:
        digest = hashlib.file_digest(handle, "sha256").hexdigest()
    if digest not in REFERENCE_CHECKPOINTS:
        raise ValueError("Expected a checksummed public AlphaDefect checkpoint")
    torch.set_num_threads(2)
    blob = torch.load(path, map_location="cpu", weights_only=True)
    config = ModelConfig(**blob["config"]["model"])
    network = PolicyValueNet(config).eval()
    load_state(network, blob["state"])

    @torch.inference_mode()
    def probabilities(obs):
        features = Ragged.from_obs([obs], np.full(1, mode, dtype=np.int64))
        batch = collate_ragged(features, attend=config.macro_attend).to("cpu")
        logits, _ = network(batch)
        return logits[0, :obs.num_actions].float().softmax(-1).numpy()

    return REFERENCE_CHECKPOINTS[digest], probabilities


def game_vocabulary(engine_keys, reference_path, catalog_path):
    reference = json.loads(reference_path.read_text(encoding="utf-8"))
    catalog = json.loads(catalog_path.read_text(encoding="utf-8"))
    names = {record["key"]: record for record in catalog["entities"]}
    names.update({record["key"]: record for record in reference})
    return [names.get(key, {"key": key, "name": key.split(".", 1)[-1].replace("_", " ").title()})
            for key in engine_keys]


def combat_payload(obs, vocab, describe, item_id):
    # The upstream replay serializer supplies the exact state layout used in offline training.
    row = describe(obs, 0, np.zeros(obs.num_actions, dtype=np.float32))
    options = row["c"]
    if len(options) != obs.num_actions:
        raise RuntimeError("Engine observation and serialized candidate counts differ")
    criteria = {f"a{i}": render_action(option, vocab) for i, option in enumerate(options)}
    payload = {"id": item_id, "state": render_state(row, vocab),
               "questions": {"action": {"type": "choice", "instructions": INSTRUCTIONS, "criteria": criteria}}}
    return payload, options


def record_battle(run, obs):
    current = run["active_battle"]
    if current is not None and (obs.done or not obs.in_combat or obs.floor != current["floor"]
                                or obs.combats_won > current["wins_before"]):
        current.update(won=obs.combats_won > current["wins_before"], hp_after=obs.hp,
                       net_hp_loss=current["hp_before"] - obs.hp)
        run["battles"].append(current)
        run["active_battle"] = None
    if obs.in_combat and not obs.done and not obs.stuck and run["active_battle"] is None:
        run["active_battle"] = {"floor": obs.floor, "hp_before": obs.hp, "wins_before": obs.combats_won}


def evaluate(args):
    root = Path(__file__).resolve().parent
    engine_root = root / "game-v0.111.0"
    sys.path.insert(0, str(engine_root / "python"))
    from sts2env import env
    from sts2env.protocol import ActionKind, DecisionKind
    from sts2rl.actor import MODE_RUN
    from sts2rl.greedy import merged_argmax
    from sts2rl.replay import describe

    env.DOTNET = root / "dotnet/dotnet"
    game_dir = (args.game_dir or root / "game_v01111").resolve(strict=True)
    game_version = json.loads((game_dir / "release_info.json").read_text(encoding="utf-8"))["version"]
    if args.game_version != game_version:
        raise ValueError(f"Requested {args.game_version}, installed experiment copy is {game_version}")
    os.environ["STS2_GAME_DIR"] = str(game_dir)
    reference_name, reference = load_reference(args.reference, mode=MODE_RUN) if args.reference else (None, None)
    predictor = None
    if args.checkpoint is not None:
        sys.path.insert(0, str(root / "NanoJev/scripts"))
        from predict_toy_decisions import DecisionPredictor

        predictor = DecisionPredictor(args.checkpoint, disable_native_triton=True)

    samples = {}
    games = []
    counts = Counter()
    if args.trace_dir is not None:
        args.trace_dir.mkdir(parents=True, exist_ok=False)
    seeds = [f"{args.seed_prefix}{i:04d}" for i in range(args.seeds)]
    with env.VecEnv(min(args.parallel, len(seeds)), labels=True) as game:
        engine_keys = game.envs[0].vocab()
        vocab = game_vocabulary(engine_keys, root / "replay_vocab.json",
                                engine_root / "engine/catalog/v0.111.0/catalog.json")
        if args.trace_dir is not None:
            dump(args.trace_dir / "vocab.json", [{**entry, "id": i, "key": engine_keys[i]}
                                                  for i, entry in enumerate(vocab)])
        for start in range(0, len(seeds), len(game)):
            wave = seeds[start:start + len(game)]
            active = {i: {"seed": seed, "battles": [], "active_battle": None,
                          "first_reference_disagreement": None} for i, seed in enumerate(wave)}
            traces = {i: [] for i in active} if args.trace_dir is not None else {}
            observations = game.reset_some({i: {"mode": "run", "character": "DEFECT", "ascension": 10,
                                                  "seed": seed, "route_summary": True} for i, seed in enumerate(wave)})
            for tick in range(args.max_decisions + 1):
                combat_inputs = {}
                for i, obs in observations.items():
                    run = active[i]
                    record_battle(run, obs)
                    if obs.done or obs.stuck or tick == args.max_decisions:
                        termination = "stuck" if obs.stuck else "done" if obs.done else "decision_limit"
                        run.pop("active_battle")
                        run.update(termination=termination, win=obs.victory, floor=obs.floor, steps=obs.steps)
                        games.append(active.pop(i))
                        if i in traces:
                            trace = traces.pop(i)
                            header = {"seed": run["seed"], "policy": reference_name, "game_version": game_version,
                                      "ascension": 10, "win": run["win"], "termination": termination, "steps": len(trace)}
                            with gzip.open(args.trace_dir / f"{run['seed']}.jsonl.gz", "xt", encoding="utf-8") as handle:
                                for row in (header, *trace):
                                    handle.write(json.dumps(row, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n")
                        print(json.dumps({k: run[k] for k in ("seed", "termination", "win", "floor", "steps")}), flush=True)
                    elif obs.num_actions <= 0:
                        raise RuntimeError(f"No legal actions for nonterminal {run['seed']}/{obs.steps}")
                    elif obs.decision == DecisionKind.COMBAT:
                        combat_inputs[i] = combat_payload(obs, vocab, describe, f"{run['seed']}-{obs.steps}")
                if not active:
                    break

                batches = [payload for i, (payload, _) in combat_inputs.items() if observations[i].num_actions > 1]
                choices = {}
                if predictor is not None and batches:
                    scored = predictor.predict({"states": batches}, batch_questions=len(batches))
                    choices = {row["id"]: row["answers"]["action"] for row in scored["states"]}
                actions = [None] * len(game)
                for i, run in active.items():
                    obs = observations[i]
                    chosen = 0
                    teacher_probs = None
                    if i in combat_inputs:
                        payload, options = combat_inputs[i]
                        if payload["id"] in choices:
                            answer = choices[payload["id"]]
                            probabilities = np.asarray([answer["probabilities"][f"a{j}"] for j in range(obs.num_actions)])
                            chosen = merged_argmax(obs, probabilities)
                            if reference is not None and run["first_reference_disagreement"] is None:
                                reference_choice = merged_argmax(obs, reference(obs))
                                if options[chosen] != options[reference_choice]:
                                    run["first_reference_disagreement"] = {
                                        "floor": obs.floor, "step": obs.steps, "input": payload,
                                        "chosen": chosen, "reference": reference_choice,
                                        "student_probabilities": answer["probabilities"],
                                    }
                        elif reference is not None and obs.num_actions > 1:
                            teacher_probs = reference(obs)
                            chosen = merged_argmax(obs, teacher_probs)
                        kind = ACTIONS[options[chosen][0]]
                        counts[kind] += 1
                        if kind not in samples:
                            samples[kind] = {"seed": run["seed"], "step": obs.steps, "selected": chosen,
                                             "engine_label": obs.labels[chosen] if len(obs.labels) == obs.num_actions else None,
                                             "raw_option": options[chosen], "input": payload}
                    elif reference is not None and obs.num_actions > 1:
                        teacher_probs = reference(obs)
                        chosen = merged_argmax(obs, teacher_probs)
                    elif obs.decision == DecisionKind.CARD_SELECT:
                        chosen = next((j for j, candidate in enumerate(obs.cand_ints)
                                       if candidate[0] == ActionKind.CONFIRM_SELECTION), 0)
                    if not 0 <= chosen < obs.num_actions:
                        raise RuntimeError(f"Illegal candidate {chosen} for {run['seed']}/{obs.steps}")
                    if i in traces:
                        if teacher_probs is None:
                            teacher_probs = np.ones(1, dtype=np.float32)
                        row = describe(obs, chosen, teacher_probs)
                        row["pr"] = [[j, float(p)] for j, p in enumerate(teacher_probs)]
                        if len(row["c"]) != len(row["pr"]):
                            raise RuntimeError("Trace probability vector does not align with legal candidates")
                        traces[i].append(row)
                    actions[i] = chosen
                next_frames = game.step(actions)
                observations = {i: next_frames[i] for i in active}

    battles = [battle for game in games for battle in game["battles"]]
    summary = {"game_version": game_version, "ascension": 10, "character": "DEFECT",
               "policy": str(args.checkpoint) if args.checkpoint else reference_name or "first legal combat action",
               "noncombat_policy": reference_name or "first legal option; confirm card selections when allowed",
               "reference_mode": MODE_RUN if reference else None,
               "route_summary": True,
               "engine_parallel": min(args.parallel, args.seeds),
               "seed_count": len(games), "complete_games": sum(g["termination"] == "done" for g in games),
               "run_win_rate": statistics.mean(g["win"] for g in games),
               "mean_floor": statistics.mean(g["floor"] for g in games), "combat_count": len(battles),
               "combat_win_rate": statistics.mean(b["won"] for b in battles) if battles else None,
               "mean_net_hp_loss": statistics.mean(b["net_hp_loss"] for b in battles) if battles else None,
               "combat_actions": dict(counts)}
    dump(args.output, {"summary": summary, "runs": games, "sample_actions": samples})
    print(json.dumps(summary), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--game-version", required=True)
    parser.add_argument("--game-dir", type=Path)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--reference", type=Path, help="Use a verified public AlphaDefect checkpoint")
    parser.add_argument("--trace-dir", type=Path, help="Save full teacher-only trajectories and legal action probabilities")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seeds", type=int, default=24)
    parser.add_argument("--parallel", type=int, default=4)
    parser.add_argument("--seed-prefix", default="NJ")
    parser.add_argument("--max-decisions", type=int, default=3000)
    args = parser.parse_args()
    if min(args.seeds, args.max_decisions, args.parallel) <= 0 or args.output.exists():
        parser.error("Use positive budgets and a fresh output file")
    if not args.seed_prefix.isascii() or not args.seed_prefix.isalnum():
        parser.error("Seed prefixes must be alphanumeric ASCII")
    if args.trace_dir is not None and (not args.reference or args.checkpoint or args.trace_dir.exists()):
        parser.error("Full teacher traces require a reference, no student checkpoint, and a fresh trace directory")
    evaluate(args)


if __name__ == "__main__":
    main()
