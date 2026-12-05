"""Compare teacher and student combat and macro policies on the same A10 seeds."""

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

WORK = Path(__file__).resolve().parent
ROOT = WORK.parent
SCALE = ROOT / "defect_distill_scale_20261129"
sys.path[:0] = [str(ROOT / "defect_clear_20261128"), str(SCALE)]

from clear_runs import (ENGINE, Encoder, Renderer, configure_cuda, describe, env,
                        game_vocabulary, make_model, merged_argmax, predictions,
                        record_battle, reset_spec, write_json)
from collect_teacher import load_teacher, probabilities


ROLE = {"A": ("teacher", "teacher"), "B": ("student", "student"),
        "C": ("student", "teacher"), "D": ("teacher", "student")}
CHECKPOINT = SCALE / "runs/stage3/best.pt"
BASELINE = SCALE / "online/independent.json"
TEACHER = ROOT / "teacher_audit/student_e_v165018.pt"


class CandidateOrders:
    """Pass rollout-specific permutations to the existing student scorer."""

    def __init__(self, orders):
        self.orders = iter(orders)

    def shuffle(self, indices):
        order = next(self.orders)
        if len(order) != len(indices):
            raise RuntimeError("Candidate count changed during scoring")
        indices[:] = order


def previous_results(version):
    doc = json.loads(BASELINE.read_text(encoding="utf-8"))
    records = doc["runs"]
    seeds = [f"SFE{i:04d}" for i in range(192)]
    summary = doc["summary"]
    if (sorted(r["seed"] for r in records) != seeds or summary["seed_count"] != 192
            or summary["game_version"] != version or summary["ascension"] != 10
            or not summary["student_only"] or summary["teacher_mix"] != 0
            or summary["wins"] != sum(r["win"] for r in records)
            or Path(summary["checkpoint"]).resolve() != CHECKPOINT.resolve()):
        raise ValueError("Saved B does not match the seed, game or student checkpoint protocol")
    return seeds, records


def run_arms(seeds, game, output, slots_per_arm, max_decisions, check_teacher):
    configure_cuda()
    torch.set_float32_matmul_precision("highest")
    teacher, config = load_teacher(TEACHER)
    teacher.cuda()
    cpu_teacher, _ = load_teacher(TEACHER) if check_teacher else (None, None)
    weight = torch.load(CHECKPOINT, map_location="cpu", weights_only=True, mmap=True)
    model_dir = ROOT / "qwen3-0.6b"
    student = make_model(model_dir, weight["kind"])
    student.load_state_dict(weight["state"])
    encoder = Encoder(model_dir, rules=weight["rules"], kind=weight["kind"],
                      max_prefix=weight["max_prefix"])
    del weight
    student.cuda().eval()

    arms = ("A", "C", "D")
    waves = {arm: 0 for arm in arms}
    completed = {arm: [] for arm in arms}
    rng = {arm: random.Random(7540) for arm in arms}
    checked = Counter()
    max_difference = 0.0
    active = {}
    frames = {}
    started = time.perf_counter()
    with (output / "completed.jsonl").open("x", encoding="utf-8") as log, \
            env.VecEnv(slots_per_arm * len(arms), labels=True) as engine:
        keys = engine.envs[0].vocab()
        vocab = game_vocabulary(keys, ROOT / "replay_vocab.json",
                                ENGINE / "engine/catalog/v0.111.0/catalog.json")
        renderer = Renderer(vocab, game / "res/localization/eng")
        while True:
            for slot, obs in frames.items():
                row = active[slot]
                record_battle(row, obs)
                if not (obs.done or obs.stuck or row["steps"] == max_decisions):
                    continue
                reason = "stuck" if obs.stuck else "done" if obs.done else "limit"
                row.update(win=bool(obs.victory and reason == "done"), floor=obs.floor,
                           hp=obs.hp, termination=reason)
                row.pop("active_battle")
                completed[row["arm"]].append(active.pop(slot))
                log.write(json.dumps(row, allow_nan=False) + "\n")
                log.flush()
                if len(completed[row["arm"]]) % 16 == 0:
                    print(row["arm"], len(completed[row["arm"]]), "of", len(seeds), "completed", flush=True)

            pending = {}
            running_arms = {row["arm"] for row in active.values()}
            for j, arm in enumerate(arms):
                start = waves[arm]
                if arm in running_arms or start >= len(seeds):
                    continue
                for i, seed in enumerate(seeds[start:start + slots_per_arm]):
                    slot = j * slots_per_arm + i
                    active[slot] = {"seed": seed, "arm": arm, "steps": 0, "choices": Counter(),
                                    "battles": [], "active_battle": None}
                    pending[slot] = reset_spec(seed)
                waves[arm] += slots_per_arm
            if not active:
                break
            frames.update(engine.reset_some(pending))
            frames = {i: frames[i] for i in sorted(active)}
            actions = [None] * len(engine)
            student_frames, teacher_frames, orders = {}, {}, []
            for slot, obs in frames.items():
                row = active[slot]
                if obs.num_actions < 1:
                    raise RuntimeError(f"No legal candidate in {row['arm']}/{row['seed']}")
                if obs.num_actions == 1:
                    actions[slot] = 0
                    continue
                combat = bool(obs.in_combat or obs.decision == 1)
                phase = "combat" if combat else "macro"
                source = ROLE[row["arm"]][0 if combat else 1]
                row["choices"][f"{source}_{phase}"] += 1
                # Advance the same per-arm RNG for every multi-action state as full student play.
                order = list(range(obs.num_actions))
                rng[row["arm"]].shuffle(order)
                if source == "student":
                    student_frames[slot] = obs
                    orders.append(order)
                else:
                    teacher_frames[slot] = (obs, phase)

            if teacher_frames:
                torch.set_float32_matmul_precision("highest")
                scores = probabilities([obs for obs, _ in teacher_frames.values()], teacher, config, "cuda")
                for (slot, (obs, phase)), probs in zip(teacher_frames.items(), scores):
                    actions[slot] = merged_argmax(obs, probs)
                    if cpu_teacher is not None and checked[phase] < 12:
                        expected = probabilities([obs], cpu_teacher, config, "cpu")[0]
                        difference = float(np.max(np.abs(probs - expected)))
                        max_difference = max(max_difference, difference)
                        if difference > 3e-4 or actions[slot] != merged_argmax(obs, expected):
                            raise ValueError("Batched teacher does not match CPU teacher")
                        checked[phase] += 1
            if student_frames:
                torch.set_float32_matmul_precision("high")
                picks = predictions(student, encoder, renderer, student_frames, CandidateOrders(orders))
                for slot, action in picks.items():
                    actions[slot] = action
            for slot, obs in frames.items():
                if actions[slot] is None or not 0 <= actions[slot] < obs.num_actions:
                    raise ValueError(f"Invalid routed action for engine slot {slot}")
                active[slot]["steps"] += 1
            following = engine.step(actions)
            frames = {i: following[i] for i in active}

    for arm, records in completed.items():
        if sorted(r["seed"] for r in records) != seeds:
            raise ValueError(f"Incomplete seed set for {arm}")
        routes = Counter()
        for row in records:
            routes.update(row["choices"])
        expected = {f"{source}_{phase}" for source, phase in zip(ROLE[arm], ("combat", "macro"))}
        if set(routes) != expected:
            raise ValueError(f"Unexpected routing for {arm}: {routes}")
        print(arm, len(records), "wins", sum(r["win"] for r in records), "routes", dict(routes), flush=True)
    if check_teacher and (checked["combat"] < 1 or checked["macro"] < 1):
        raise ValueError("Teacher parity check needs both combat and macro states")
    print("teacher parity", dict(checked), "max probability error", max_difference, flush=True)
    return completed, time.perf_counter() - started


def metrics(records):
    battles = [battle for r in records for battle in r["battles"]]
    return {"games": len(records), "wins": sum(r["win"] for r in records),
            "clear_rate": statistics.mean(r["win"] for r in records),
            "mean_floor": statistics.mean(r["floor"] for r in records),
            "reached_floor_45": sum(r["floor"] >= 45 for r in records),
            "battle_win_rate": statistics.mean(b["won"] for b in battles) if battles else None,
            "terminations": dict(Counter(r["termination"] for r in records))}


def compare(base, variant):
    first = {r["seed"]: r for r in base}
    second = {r["seed"]: r for r in variant}
    assert first.keys() == second.keys()
    differences = np.array([int(second[s]["win"]) - int(first[s]["win"]) for s in sorted(first)])
    rng = np.random.default_rng(62027)
    intervals = rng.choice(differences, (5000, len(differences)), replace=True).mean(axis=1)
    return {"clear_rate_delta": float(differences.mean()),
            "paired_bootstrap_ci95": np.quantile(intervals, [0.025, 0.975]).tolist(),
            "new_wins": int((differences == 1).sum()), "lost_wins": int((differences == -1).sum()),
            "mean_floor_delta": statistics.mean(second[s]["floor"] - first[s]["floor"] for s in first)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--slots-per-arm", type=int, default=8)
    args = parser.parse_args()
    if args.output.exists() or args.slots_per_arm < 1:
        parser.error("Use a fresh output directory and positive engine count")
    game = WORK / "game"
    version = json.loads((game / "release_info.json").read_text(encoding="utf-8"))["version"]
    if version != "v0.111.1":
        raise ValueError(f"Unexpected game version {version}")
    os.environ["STS2_GAME_DIR"] = str(game)
    env.DOTNET = ROOT / "dotnet/dotnet"
    seeds, saved_b = previous_results(version)
    if args.smoke:
        seeds = seeds[:2]
    args.output.mkdir()
    records, elapsed = run_arms(seeds, game, args.output, min(args.slots_per_arm, len(seeds)),
                                250 if args.smoke else 3000, check_teacher=True)
    if not args.smoke:
        records["B"] = saved_b
    report = {"game_version": version, "ascension": 10, "seed_count": len(seeds),
              "seconds": elapsed, "roles": ROLE, "student": str(CHECKPOINT), "teacher": str(TEACHER),
              "saved_B": str(BASELINE), "arms": {arm: metrics(records[arm]) for arm in sorted(records)}}
    if not args.smoke:
        report["paired"] = {"ops_given_student_combat": compare(records["B"], records["C"]),
                            "combat_given_student_ops": compare(records["B"], records["D"]),
                            "combat_given_teacher_ops": compare(records["C"], records["A"]),
                            "ops_given_teacher_combat": compare(records["D"], records["A"])}
    write_json(args.output / "report.json", report)
    print(json.dumps(report, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
