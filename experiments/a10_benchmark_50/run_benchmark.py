"""Run Effect49K and Tactical14K on the same versioned A10 manifest."""
import argparse
import hashlib
import json
from pathlib import Path
import random
import statistics
import sys
import time

WORK = Path(__file__).resolve().parent
ROOT = WORK.parent
MANIFEST = WORK / "seed_manifest.json"
MANIFEST_SHA = "8e7ba86684ee38cb68b5d2716fc5bf5bda3791cb3a8fe3d54f27634fe7782f2d"
CHECKPOINTS = {
    "effects49k": {
        "name": "效果49K",
        "path": "defect_qwen4b_effects_20261130/train/adapter.pt",
        "sha256": "91de9e297cbd8dcc1e82bf8e55f36ba10eaccd32ecaeca77e59cc08f66ea17af",
    },
    "tactical14k": {
        "name": "战术14K",
        "path": "defect_qwen4b_tactical_reason_20261201/run/adapter_14336.pt",
        "sha256": "14ec8224f87b2759f30dc80c5f83048e2661eb92fbc75ff6a3d7ddcab02130b3",
    },
}
sys.path.insert(0, str(ROOT / "defect_qwen4b_a10_retry_20261201"))
from evaluate import MAX_DECISIONS, play, rollout, save
import torch


def sha256(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def spec():
    if sha256(MANIFEST) != MANIFEST_SHA:
        raise ValueError("A10-Test50-v1 manifest checksum mismatch")
    dataset = json.loads(MANIFEST.read_text(encoding="utf-8"))
    seeds = dataset["seeds"]
    if (dataset["name"] != "A10-Test50-v1" or len(seeds) != 50 or len(set(seeds)) != 50
            or dataset["game_version"] != "v0.111.1" or dataset["mode"] != "run"
            or dataset["character"] != "DEFECT" or dataset["ascension"] != 10):
        raise ValueError("Unexpected fixed benchmark configuration")
    return dataset


def seed_result(directory, seed):
    path = directory / f"{seed}.json"
    if path.is_file():
        record = json.loads(path.read_text(encoding="utf-8"))
        if record["seed"] != seed:
            raise ValueError(f"Mismatched seed in {path}")
        return record
    return {"seed": seed, "termination": "missing", "win": False, "replay_verified": False}


def complete(record):
    return record["termination"] == "done" and record["replay_verified"]


def play_wave(seeds, model, tokenizer, tokens, game, directory):
    try:
        play(seeds, model, tokenizer, tokens, game, directory)
        return
    except (torch.OutOfMemoryError, rollout.env.EngineError, BrokenPipeError, EOFError) as error:
        print(json.dumps({"wave_issue": type(error).__name__, "seeds":seeds, "detail":str(error)}), flush=True)
        issue_name, issue_text = type(error).__name__, str(error)
    torch.cuda.empty_cache()
    unplayed = [seed for seed in seeds if seed_result(directory,seed)["termination"] == "missing"]
    if len(seeds) == 1:
        if unplayed:
            save(directory/f"{seeds[0]}.json", {"seed":seeds[0],"win":False,"replay_verified":False,
                     "termination":"engine_or_runtime_error","issue":issue_name,"detail":issue_text})
        return
    size = max(1,len(seeds)//2)
    for start in range(0,len(unplayed),size):
        play_wave(unplayed[start:start+size],model,tokenizer,tokens,game,directory)


def describe(records):
    done = [row for row in records if complete(row)]
    return {"requested":len(records), "completed":len(done), "wins":sum(r["win"] for r in done),
            "win_rate":sum(r["win"] for r in done)/len(done) if done else None,
            "mean_floor":statistics.mean(r["floor"] for r in done) if done else None,
            "median_floor":statistics.median(r["floor"] for r in done) if done else None,
            "max_floor":max((r["floor"] for r in done),default=None),
            "mean_battles_won":statistics.mean(r["battles_won"] for r in done) if done else None,
            "incomplete":[r["seed"] for r in records if not complete(r)]}


def run_weight(key,seeds,parallel,output):
    definition = CHECKPOINTS[key]
    source = ROOT / definition["path"]
    if sha256(source) != definition["sha256"]:
        raise ValueError(f"Checkpoint checksum mismatch for {key}")
    started = time.monotonic()
    directory = output/key
    directory.mkdir(exist_ok=True)
    previous = [seed_result(directory,seed) for seed in seeds]
    pending = [row["seed"] for row in previous if row["termination"] == "missing"]
    if pending:
        game = rollout.game_setup()
        tokenizer, model = rollout.load_policy(source)
        tokens = rollout.label_tokens(tokenizer,rollout.action_labels(tokenizer))
        for start in range(0,len(pending),parallel):
            wave = pending[start:start+parallel]
            print(json.dumps({"model":key,"completed_before_wave":len(seeds)-len(pending)+start,
                              "wave":wave,"elapsed_seconds":round(time.monotonic()-started,1)}),flush=True)
            play_wave(wave,model,tokenizer,tokens,game,directory)
            print(json.dumps({"model":key,**describe([seed_result(directory,seed) for seed in seeds])}),flush=True)
        del model
        torch.cuda.empty_cache()
    records = [seed_result(directory,seed) for seed in seeds]
    metrics = describe(records)
    save(directory/"summary.json", {"name":definition["name"],"checkpoint_sha256":definition["sha256"],
                                    "metrics":metrics,"runs":records,"seconds":round(time.monotonic()-started,1)})
    return metrics,records


def paired_result(left,right):
    pairs = []
    for a,b in zip(left,right,strict=True):
        if a["seed"] != b["seed"]:
            raise ValueError("Seed order changed")
        if complete(a) and complete(b):
            pairs.append({"seed":a["seed"],"effects49k_floor":a["floor"],"tactical14k_floor":b["floor"],
                          "effects49k_win":a["win"],"tactical14k_win":b["win"]})
    delta = [r["tactical14k_floor"]-r["effects49k_floor"] for r in pairs]
    if not delta:
        return {"n":0,"runs":[]}
    rng = random.Random(602619)
    bootstrap = sorted(statistics.mean(rng.choices(delta,k=len(delta))) for _ in range(10000))
    return {"n":len(delta),"mean_floor_delta_tactical_minus_effects":statistics.mean(delta),
            "mean_floor_delta_seed_bootstrap_95":[bootstrap[250],bootstrap[9749]],
            "tactical14k_deeper":sum(d>0 for d in delta),"effects49k_deeper":sum(d<0 for d in delta),
            "same_floor":delta.count(0),
            "tactical14k_only_wins":sum(r["tactical14k_win"] and not r["effects49k_win"] for r in pairs),
            "effects49k_only_wins":sum(r["effects49k_win"] and not r["tactical14k_win"] for r in pairs),
            "runs":pairs}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parallel",type=int,default=10)
    args=parser.parse_args()
    dataset=spec()
    if not 1 <= args.parallel <= len(dataset["seeds"]):
        parser.error("Parallelism must be between 1 and 50")
    output=WORK/"results_direct_20261201"
    output.mkdir(exist_ok=True)
    config={"manifest_sha256":MANIFEST_SHA,"dataset":dataset,"checkpoints":CHECKPOINTS,
            "decode":"action_first","prompt":"shared effects renderer",
            "parallel":args.parallel,"max_decisions":MAX_DECISIONS}
    config_path=output/"config.json"
    if config_path.is_file() and json.loads(config_path.read_text(encoding="utf-8")) != config:
        raise ValueError("Saved results belong to another benchmark configuration")
    save(config_path,config)
    started = time.monotonic()
    results = {key:run_weight(key,dataset["seeds"],args.parallel,output) for key in CHECKPOINTS}
    comparison = paired_result(results["effects49k"][1],results["tactical14k"][1])
    report = {"config":config,"models":{key:result[0] for key,result in results.items()},
              "paired":comparison,"seconds":round(time.monotonic()-started,1)}
    save(output/"summary.json",report)
    print(json.dumps({"models":report["models"],"paired_n":comparison["n"],"seconds":report["seconds"]}),flush=True)


if __name__=="__main__":
    main()
