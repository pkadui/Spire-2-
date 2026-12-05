"""Collect complete student rollouts with teacher labels and audit a fixed sample."""

import argparse
from collections import Counter, defaultdict
import gzip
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
                        game_vocabulary, make_model, merged_argmax, reset_spec, write_json)
from collect_teacher import load_teacher, probabilities
from data_transfer import get_class_ids, load_run, write_rows
from sts2rl.greedy import equivalence_classes
from transfer_policy import collate, microbatches

STUDENT = SCALE / "runs/stage3/best.pt"
TEACHER = ROOT / "teacher_audit/student_e_v165018.pt"
QUOTAS = {(True, False): 15600, (True, True): 4900,
          (False, False): 3850, (False, True): 650}


def bucket(row):
    return bool(row["g"][8] or row["d"] == 1), row["g"][0] >= 2


def coverage(counts):
    return {("combat" if combat else "macro") + ("_late" if late else "_early"): counts.get((combat, late), 0)
            for combat, late in QUOTAS}


def select_keys(strata, target, quotas, seed):
    rng = random.Random(seed)
    if quotas is None:
        return set(rng.sample(sorted(key for entries in strata.values() for key in entries), target))
    shortages = {key: count - len(strata[key]) for key, count in quotas.items() if len(strata[key]) < count}
    if shortages:
        raise ValueError(f"Insufficient decisions in strata: {shortages}")
    return {key for group, count in quotas.items() for key in rng.sample(sorted(strata[group]), count)}


@torch.inference_mode()
def student_probabilities(model, encoder, rows, rng):
    if not rows:
        return []
    result = []
    for part in microbatches(encoder.encode(rows), 8192, 10):
        inputs, _, _, permutations = collate(part, rng, "cuda")
        with torch.autocast("cuda", dtype=torch.bfloat16):
            scores = model(*inputs).softmax(-1).cpu().numpy()
        for order, probs in zip(permutations, scores):
            canonical = np.empty(len(order), dtype=np.float32)
            canonical[order] = probs[:len(order)]
            result.append(canonical)
    return result


def collect(output, game, version, args, quotas):
    configure_cuda()
    teacher, config = load_teacher(TEACHER)
    teacher.cuda()
    cpu_teacher, _ = load_teacher(TEACHER)
    checkpoint = torch.load(args.student, map_location="cpu", weights_only=True, mmap=True)
    model_dir = ROOT / "qwen3-0.6b"
    student = make_model(model_dir, checkpoint["kind"])
    student.load_state_dict(checkpoint["state"])
    encoder = Encoder(model_dir, rules=checkpoint["rules"], kind=checkpoint["kind"],
                      max_prefix=checkpoint["max_prefix"])
    del checkpoint
    student.cuda().eval()
    trace_dir = output / "traces"
    trace_dir.mkdir()
    rng = random.Random(7540)
    completed = []
    available = 0
    counts = Counter()
    checked = Counter()
    max_error = 0.0
    with env.VecEnv(args.parallel, labels=True) as engine:
        keys = engine.envs[0].vocab()
        vocab = game_vocabulary(keys, ROOT / "replay_vocab.json", ENGINE / "engine/catalog/v0.111.0/catalog.json")
        write_json(trace_dir / "vocab.json", [{**entry, "id": i, "key": keys[i]} for i, entry in enumerate(vocab)])
        loc = game / "res/localization/eng"
        renderer = Renderer(vocab, loc)
        for start in range(0, args.max_seeds, args.parallel):
            size = min(args.parallel, args.max_seeds - start)
            active = {i: {"seed": f"{args.seed_prefix}{start+i:05d}", "steps": 0, "decisions": []} for i in range(size)}
            frames = engine.reset_some({i: reset_spec(r["seed"]) for i, r in active.items()})
            while active:
                for slot, obs in frames.items():
                    run = active[slot]
                    if not (obs.done or obs.stuck or run["steps"] >= 3000):
                        continue
                    active.pop(slot)
                    status = "stuck" if obs.stuck else "done" if obs.done else "limit"
                    rows = run.pop("decisions")
                    summary = {**run, "game_version": version, "ascension": 10, "win": bool(obs.victory and status == "done"),
                               "floor": obs.floor, "termination": status, "multi_action": sum(len(r["c"]) >= 2 for r in rows),
                               "teacher_interventions": 0}
                    write_rows(trace_dir / (run["seed"] + ".jsonl.gz"), (summary, *rows))
                    if status == "done":
                        available += summary["multi_action"]
                        counts.update(bucket(row) for row in rows if len(row["c"]) >= 2)
                    completed.append(summary)
                if not active:
                    break
                choices = {i: frames[i] for i in sorted(active) if frames[i].num_actions > 1}
                actions = [None] * len(engine)
                views = [describe(obs, 0, np.zeros(obs.num_actions, dtype=np.float32)) for obs in choices.values()]
                torch.set_float32_matmul_precision("high")
                encoded_rows = [{**renderer.render(v), "p": [0.0] * len(v["c"]), "classes": get_class_ids(v)} for v in views]
                student_p = student_probabilities(student, encoder, encoded_rows, rng)
                # Choose all behavior actions before scoring the teacher.
                view_data = {}
                for (i, obs), view, probs in zip(choices.items(), views, student_p):
                    actions[i] = merged_argmax(obs, probs)
                    view_data[i] = (view, probs)
                if choices:
                    torch.set_float32_matmul_precision("highest")
                    probs_by_slot = probabilities(list(choices.values()), teacher, config, "cuda")
                    for (i, obs), teacher_p in zip(choices.items(), probs_by_slot):
                        row, probs = view_data[i]
                        phase = "combat" if row["g"][8] or row["d"] == 1 else "macro"
                        row["a"] = merged_argmax(obs, teacher_p)
                        if checked[phase] < 12:
                            expected = probabilities([obs], cpu_teacher, config, "cpu")[0]
                            error = float(np.abs(expected - teacher_p).max())
                            max_error = max(max_error, error)
                            if error > 3e-4 or row["a"] != merged_argmax(obs, expected):
                                raise ValueError("Teacher batch failed CPU parity check")
                            checked[phase] += 1
                        row["pr"] = [[j, float(p)] for j, p in enumerate(teacher_p)]
                        row["student_pr"] = [[j, float(p)] for j, p in enumerate(probs)]
                        row["executed"] = actions[i]
                        row["eq"] = equivalence_classes(obs)
                        active[i]["decisions"].append(row)
                for i, run in active.items():
                    obs = frames[i]
                    if obs.num_actions == 1:
                        actions[i] = 0
                        row = describe(obs, 0, np.ones(1, dtype=np.float32))
                        row.update(pr=[[0, 1.0]], student_pr=[[0, 1.0]], executed=0, eq=[0])
                        run["decisions"].append(row)
                    if actions[i] is None or not 0 <= actions[i] < obs.num_actions:
                        raise ValueError(f"Invalid student action for {run['seed']}")
                    run["steps"] += 1
                following = engine.step(actions)
                frames = {i: following[i] for i in active}
            print(json.dumps({"trajectories": len(completed), "multi_action": available,
                              "coverage": coverage(counts)}), flush=True)
            if available >= args.target and (quotas is None or all(counts[k] >= n for k, n in quotas.items())):
                break
    if (available < args.target or set(checked) != {"combat", "macro"}
            or (quotas is not None and any(counts[k] < n for k, n in quotas.items()))):
        raise RuntimeError(f"Insufficient complete rollouts or teacher parity coverage: {coverage(counts)}")
    return completed, renderer, dict(checked), max_error


def probabilities_in_order(entries, n):
    if [key for key, _ in entries] != list(range(n)):
        raise ValueError("Candidate probability keys are incomplete or reordered")
    values = np.asarray([value for _, value in entries], dtype=np.float64)
    if not np.isfinite(values).all() or min(values) < 0 or abs(float(values.sum()) - 1) > 1e-5:
        raise ValueError("Invalid policy probabilities")
    return values


def group_stats(entries):
    return {"n": len(entries), **{metric: statistics.mean(entry[metric] for entry in entries)
                                 for metric in ("strict", "merged", "kl", "teacher_preference_gap",
                                                "confident_disagreement")}}


def audit(output, trajectories, renderer, target, quotas):
    raw = {}
    trajectories = [run for run in trajectories if run["termination"] == "done"]
    for run in trajectories:
        path = output / "traces" / (run["seed"] + ".jsonl.gz")
        with gzip.open(path, "rt", encoding="utf-8") as handle:
            header = json.loads(next(handle))
            if header != run or header["termination"] != "done":
                raise ValueError(f"Incomplete or inconsistent replay: {path}")
            n_steps = 0
            for i, line in enumerate(handle):
                row = json.loads(line)
                n = len(row["c"])
                p = probabilities_in_order(row["pr"], n)
                q = probabilities_in_order(row["student_pr"], n)
                eq = row["eq"]
                if len(eq) != n or any(not 0 <= k <= j or eq[k] != k for j, k in enumerate(eq)):
                    raise ValueError("Invalid equivalence classes")
                teacher_mass = np.bincount(eq, weights=p, minlength=n)
                student_mass = np.bincount(eq, weights=q, minlength=n)
                if row["executed"] != student_mass.argmax() or row["a"] != teacher_mass.argmax():
                    raise ValueError("Recorded behavior or teacher action disagrees with its probabilities")
                if n >= 2:
                    key = (header["seed"], i)
                    if key in raw:
                        raise ValueError(f"Duplicate seed and step: {key}")
                    raw[key] = row
                n_steps += 1
            if n_steps != header["steps"]:
                raise ValueError(f"Wrong step count: {path}")
    strata = defaultdict(list)
    for key, row in raw.items():
        strata[bucket(row)].append(key)
    sampled = select_keys(strata, target, quotas, 82211)
    groups = defaultdict(list)
    dataset = []
    examples = {"combat": [], "macro": []}
    sample_sizes = Counter()
    for run in trajectories:
        path = output / "traces" / (run["seed"] + ".jsonl.gz")
        for row in load_run(path, renderer):
            key = (row["seed"], row["index"])
            if key not in sampled:
                continue
            source = raw[key]
            eq = source["eq"]
            p = np.asarray(row["p"])
            q = np.asarray([v for _, v in source["student_pr"]])
            masses = np.bincount(eq, weights=p)
            preferred = source["a"]
            chosen = source["executed"]
            teacher_mass = float(masses[eq[preferred]])
            chosen_mass = float(masses[eq[chosen]])
            match = eq[chosen] == eq[preferred]
            kl = float((p * (np.log(np.maximum(p, 1e-20)) - np.log(np.maximum(q, 1e-20)))).sum())
            values = {"strict": int(q.argmax()) == preferred, "merged": match, "kl": kl,
                      "teacher_preference_gap": teacher_mass - chosen_mass,
                      "confident_disagreement": not match and teacher_mass >= 0.8 and chosen_mass <= 0.2}
            phase = "combat" if row["combat"] else "macro"
            groups["all"].append(values)
            groups[phase].append(values)
            groups["type/" + row["state"].split("\n", 1)[0]].append(values)
            groups["act/" + str(source["g"][0] + 1)].append(values)
            sample_sizes[len(p)] += 1
            dataset.append({**row, "rules": [], "heldout": False, "heldout_option": False,
                            "classes": eq, "student_p": q.tolist(), "student_action": chosen})
            if values["confident_disagreement"]:
                item = {"seed": key[0], "index": key[1], "floor": source["g"][1], "state": row["state"],
                        "teacher_action": row["actions"][preferred], "student_action": row["actions"][chosen],
                        "teacher_mass": teacher_mass, "teacher_mass_on_student_action": chosen_mass}
                examples[phase].append(item)
    if len(dataset) != target:
        raise ValueError("The serialized dataset does not match the selected sample")
    write_rows(output / "pilot.jsonl.gz", dataset)
    write_json(output / "disagreements.json", {phase: sorted(rows, key=lambda r: r["teacher_mass_on_student_action"])[:8]
                                               for phase, rows in examples.items()})
    return {"raw_multi_action": len(raw), "sampled": len(dataset), "sampled_seeds": len({r["seed"] for r in dataset}),
            "raw_coverage": coverage({k: len(v) for k, v in strata.items()}),
            "sampled_coverage": coverage(Counter(bucket(raw[key]) for key in sampled)),
            "candidate_count_histogram": dict(sorted(sample_sizes.items())),
            "metrics": {group: group_stats(rows) for group, rows in groups.items()}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--student", type=Path, default=STUDENT)
    parser.add_argument("--seed-prefix", required=True)
    parser.add_argument("--target", type=int, default=25000)
    parser.add_argument("--parallel", type=int, default=12)
    parser.add_argument("--max-seeds", type=int, default=144)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.output.exists() or min(args.parallel, args.target, args.max_seeds) < 1:
        parser.error("Use a fresh output and positive budgets")
    if not args.seed_prefix.isascii() or not args.seed_prefix.startswith("OPD") or not args.seed_prefix.isalnum():
        parser.error("Use an OPD-prefixed training seed series")
    quotas = None if args.smoke else QUOTAS
    if quotas is not None and args.target != sum(quotas.values()):
        parser.error("The formal comparison budget is 25,000 decisions per round")
    game = WORK / "game"
    version = json.loads((game / "release_info.json").read_text(encoding="utf-8"))["version"]
    if version != "v0.111.1":
        raise ValueError(f"Unexpected game version {version}")
    os.environ["STS2_GAME_DIR"] = str(game)
    env.DOTNET = ROOT / "dotnet/dotnet"
    args.output.mkdir()
    started = time.perf_counter()
    trajectories, renderer, checks, error = collect(args.output, game, version, args, quotas)
    report = audit(args.output, trajectories, renderer, args.target, quotas)
    report.update(game_version=version, ascension=10, student=str(args.student.resolve()), teacher=str(TEACHER),
                  runs=trajectories, teacher_gpu_cpu_checks=checks, max_probability_error=error,
                  seconds=time.perf_counter() - started)
    write_json(args.output / "report.json", report)
    print(json.dumps({k: v for k, v in report.items() if k not in {"runs", "candidate_count_histogram"}}), flush=True)


if __name__ == "__main__":
    main()
