"""Select 40K distinct student states and distill legal action distributions."""

import argparse
from collections import Counter
import gzip
import json
import math
import random
import re
import time

import torch
from transformers import AutoTokenizer

from collect import EFFECTS, SOURCE, SOURCE_SHA, WORK, archive, digest, rollout, seed_spec
from dataset import fingerprint, options
from train_sft import save_adapter

TOTAL = 40000
SEED = 801739
RANK = 8
BATCH = 32
MICRO = 2
MAX_TOKENS = 2048
LR = 2e-5
GROUP_WEIGHT = 0.8
MOVES = "\n\nLegal moves:\n"
DATA = WORK / "data"
OUTPUT = WORK / "training"


def read_rows(path):
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        yield from map(json.loads, handle)


def tokenizer_and_labels():
    tok = AutoTokenizer.from_pretrained(rollout.PREVIOUS / "model", local_files_only=True, padding_side="left")
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token_id
    return tok, rollout.label_tokens(tok, rollout.action_labels(tok))


def context_ids(tokenizer, prompt):
    return tokenizer.encode(rollout.chat(tokenizer, prompt), add_special_tokens=False) + tokenizer.encode(
        "Action:", add_special_tokens=False
    )


def training_example(row, legal, rng):
    body, moves = options(row["prompt"])
    count = len(moves)
    probs = row["teacher_probs"]
    groups = row["equivalence"]
    gold, student = row["gold_index"], row["student_index"]
    if not (count > 1 and count <= len(legal) and count == len(groups) == len(probs)):
        raise ValueError(f"Misaligned actions and probabilities: {row['id']}")
    if not (0 <= gold < count and 0 <= student < count and all(0 <= g < count for g in groups)):
        raise ValueError(f"Invalid action or class ID: {row['id']}")
    if not all(math.isfinite(p) and p >= 0 for p in probs) or abs(sum(probs) - 1) > 1e-5:
        raise ValueError(f"Incomplete teacher distribution: {row['id']}")
    mass = sum(p for p, g in zip(probs, groups, strict=True) if g == groups[gold])
    if any(sum(p for p, g in zip(probs, groups, strict=True) if g == k) > mass + 1e-6 for k in set(groups)):
        raise ValueError(f"Saved teacher action has a non-maximal class: {row['id']}")
    disagree = groups[gold] != groups[student]
    critical = row["student_lethal_end"] and disagree
    weight = 1.6 if critical else 1.3 if row["family"] == "potion" or (disagree and mass >= .8) else 1.0
    order = list(range(count))
    rng.shuffle(order)
    rendered = list(moves.values())
    prompt = body + MOVES + "\n".join(f"{k}: {rendered[i]}" for k, i in zip(legal, order))
    return {**row, "prompt": prompt, "teacher_probs": [probs[i] for i in order],
            "equivalence": [groups[i] for i in order], "gold_index": order.index(gold),
            "student_index": order.index(student), "teacher_class_mass": mass, "disagrees": disagree,
            "weight": weight}


def select_records(samples, target):
    # Keep the sampled distribution mostly natural, with separate minimum representation for macro decisions.
    macro = [r for r in samples if r["phase"] == "macro"]
    combat = [r for r in samples if r["phase"] == "combat"]
    take_macro = min(len(macro), max(target // 5, target - len(combat)))
    picked = macro[:take_macro] + combat[:target-take_macro]
    if len(picked) != target:
        raise ValueError(f"Only {len(picked)} unique decisions available for target {target}")
    return picked


def build(smoke):
    split = "collect_smoke" if smoke else "on_policy"
    source = WORK / split
    destination = DATA / ("smoke" if smoke else "full")
    destination.mkdir(parents=True, exist_ok=True)
    tok, labels = tokenizer_and_labels()
    validation = list(read_rows(EFFECTS / "dev.jsonl.gz"))
    test_seeds = seed_spec()
    validation_seeds = {r["seed"] for r in validation}
    forbidden = test_seeds | validation_seeds
    hashes = {fingerprint(r["prompt"]) for r in validation}
    candidates, skipped, ids = [], Counter(), set()
    rng = random.Random(SEED)
    for file in sorted(source.glob("D4A*.jsonl.gz")):
        rows = iter(read_rows(file))
        header = next(rows)
        seed = header["seed"]
        if seed in forbidden or header["source_sha256"] != SOURCE_SHA or header["game_version"] != "v0.111.1":
            raise ValueError(f"Invalid or held-out seed {seed}")
        if not smoke and header["termination"] != "done":
            skipped["incomplete_run"] += 1
            continue
        for row in rows:
            if row["seed"] != seed or row["id"] in ids:
                raise ValueError(f"Duplicate decision or unexpected seed {row['id']}")
            ids.add(row["id"])
            key = fingerprint(row["prompt"])
            if key in hashes:
                skipped["same_prompt"] += 1
                continue
            if len(context_ids(tok, row["prompt"])) > MAX_TOKENS:
                skipped["context_too_long"] += 1
                continue
            hashes.add(key)
            candidates.append(training_example(row, tuple(labels), rng))
    rng.shuffle(candidates)
    if not smoke and len(candidates) < TOTAL:
        print(json.dumps({"eligible": len(candidates), "needed": TOTAL, "skipped": dict(skipped)}), flush=True)
        raise SystemExit(78)
    chosen = select_records(candidates, min(16, len(candidates)) if smoke else TOTAL)
    if smoke and len(chosen) < 4:
        raise ValueError("Too few smoke decisions")
    file = destination / "train.jsonl.gz"
    rollout.save_jsonl(file, chosen)
    manifest = {"rows": len(chosen), "raw_decisions": len(ids), "eligible": len(candidates),
                "source_policy_sha256": SOURCE_SHA, "teacher_sha256": digest(rollout.TEACHER),
                "seeds": len({r["seed"] for r in chosen}), "skipped": dict(skipped),
                "phase": dict(Counter(r["phase"] for r in chosen)),
                "family": dict(Counter(r["family"] for r in chosen)),
                "student_disagreement": sum(r["disagrees"] for r in chosen),
                "student_lethal_end": sum(r["student_lethal_end"] for r in chosen),
                "train_sha256": digest(file), "validation_sha256": digest(EFFECTS / "dev.jsonl.gz"),
                "heldout_test_seeds": len(test_seeds), "heldout_validation_seeds": len(validation_seeds)}
    archive(destination / "manifest.json", manifest)
    print(json.dumps(manifest), flush=True)


def encode(tok, labels, rows, *, validation):
    encoded = []
    for r in rows:
        _, moves = options(r["prompt"])
        order = list(moves)
        context = context_ids(tok, r["prompt"])
        if validation:
            item = {"gold_index": order.index(r["gold"]),
                    "matches": [k in r["equivalent"] for k in order], "state": r}
        else:
            item = {**r, "state": {"id": r["id"], "phase": r["phase"], "family": r["family"]}}
            item.pop("prompt")
        encoded.append({**item, "context": context, "candidate_ids": [labels[k] for k in order]})
    return encoded


def forward(model, pad, batch):
    height = len(batch)
    width = max(len(row["context"]) for row in batch)
    count = max(len(row["candidate_ids"]) for row in batch)
    inputs = torch.full((height, width), pad, dtype=torch.long)
    attention = torch.zeros_like(inputs, dtype=torch.bool)
    ids = torch.zeros((height, count), dtype=torch.long)
    valid = torch.zeros_like(ids, dtype=torch.bool)
    for i, row in enumerate(batch):
        n = len(row["candidate_ids"])
        sequence = row["context"]
        inputs[i, -len(sequence):] = torch.tensor(sequence)
        attention[i, -len(sequence):] = True
        ids[i, :n] = torch.tensor(row["candidate_ids"])
        valid[i, :n] = True
    inputs, attention, ids, valid = (item.cuda() for item in (inputs, attention, ids, valid))
    with torch.autocast("cuda", dtype=torch.bfloat16):
        hidden = model.model(input_ids=inputs, attention_mask=attention, use_cache=False).last_hidden_state
        legal_logits = model.get_output_embeddings()(hidden[:, -1]).gather(1, ids)
    return legal_logits.float().masked_fill(~valid, -torch.inf), valid


def soft_loss(logits, valid, targets, groups, group_weight=GROUP_WEIGHT):
    log_probs = logits.log_softmax(dim=-1)
    label_ce = -(targets * log_probs.masked_fill(~valid, 0.0)).sum(dim=1)
    student_classes = torch.zeros_like(log_probs).scatter_add(1, groups, log_probs.exp())
    teacher_classes = torch.zeros_like(targets).scatter_add(1, groups, targets)
    class_ce = -(teacher_classes * student_classes.clamp_min(torch.finfo(torch.float32).tiny).log()).sum(dim=1)
    return group_weight * class_ce + (1 - group_weight) * label_ce


def loss(model, pad, batch):
    logits, valid = forward(model, pad, batch)
    targets = torch.zeros(logits.shape)
    groups = torch.zeros(logits.shape, dtype=torch.long)
    for i, row in enumerate(batch):
        n = len(row["teacher_probs"])
        targets[i, :n] = torch.tensor(row["teacher_probs"])
        groups[i, :n] = torch.tensor(row["equivalence"])
    losses = soft_loss(logits, valid, targets.cuda(), groups.cuda())
    weights = torch.tensor([r["weight"] for r in batch], device=logits.device)
    return (losses * weights).sum()


@torch.inference_mode()
def validate(model, pad, validation):
    model.eval()
    count = Counter()
    correct = Counter()
    equivalent = Counter()
    cases = []
    for start in range(0, len(validation), 8):
        batch = validation[start:start+8]
        logits, _ = forward(model, pad, batch)
        for record, choice in zip(batch, logits.argmax(-1).tolist(), strict=True):
            state = record["state"]
            exact, match = choice == record["gold_index"], record["matches"][choice]
            cases.append({"id": state["id"], "seed": state["seed"], "phase": state["phase"],
                          "family": state["family"], "choice": choice, "exact": exact, "equivalent": match})
            for key in {"overall", state["phase"], state["family"]}:
                count[key] += 1
                correct[key] += exact
                equivalent[key] += match
    return {k: {"n": n, "exact": correct[k], "equivalent": equivalent[k]} for k, n in count.items()}, cases


def batches(data):
    rows = data.copy()
    rng = random.Random(SEED)
    rng.shuffle(rows)
    for start in range(0, len(rows), 12 * BATCH):
        block = sorted(rows[start:start+12*BATCH], key=lambda x: len(x["context"]))
        grouped = [block[i:i+BATCH] for i in range(0, len(block), BATCH)]
        rng.shuffle(grouped)
        yield from grouped


def train(smoke):
    rollout.configure_cuda()
    torch.manual_seed(SEED)
    folder = DATA / ("smoke" if smoke else "full")
    output = OUTPUT / ("smoke" if smoke else "full")
    output.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    if digest(SOURCE) != SOURCE_SHA or digest(folder/"train.jsonl.gz") != manifest["train_sha256"]:
        raise ValueError("Weights or training data changed")
    if digest(EFFECTS/"dev.jsonl.gz") != manifest["validation_sha256"]:
        raise ValueError("Validation set changed")
    tok, labels = tokenizer_and_labels()
    data = encode(tok, labels, list(read_rows(folder/"train.jsonl.gz")), validation=False)
    dev = list(read_rows(EFFECTS/"dev.jsonl.gz"))
    validation = encode(tok, labels, dev[:24] if smoke else dev, validation=True)
    if len(data) != manifest["rows"] or (not smoke and (len(data), len(validation)) != (TOTAL, 999)):
        raise ValueError("Unexpected data counts")
    progress = output / "resume.pt"
    state = torch.load(progress, map_location="cpu", weights_only=True) if progress.is_file() else None
    if state and manifest["train_sha256"] != state["data_sha256"]:
        raise ValueError("Cannot resume with a different training set")
    source = output / state["checkpoint"] if state else SOURCE
    model = rollout.load_adapter(rollout.new_model(), source, training=True, rank=RANK)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=LR, fused=True)
    started = time.monotonic()
    history = state["history"] if state else []
    seen, completed = (state["seen"], state["updates"]) if state else (0, 0)
    args = argparse.Namespace(rank=RANK)

    def evaluate(where):
        model.gradient_checkpointing_disable()
        metrics, choices = validate(model, tok.pad_token_id, validation)
        entry = {"seen": seen, "checkpoint": where, "metrics": metrics}
        history.append(entry)
        archive(output/f"validation_{seen}.json", {"summary": entry, "choices": choices})
        print(json.dumps({**entry, "seconds": round(time.monotonic()-started, 1)}), flush=True)
        model.train()
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    if state:
        opt.load_state_dict(state["optimizer"])
        model.train()
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    else:
        evaluate(str(SOURCE.relative_to(WORK.parent)))
    milestones = iter(k for k in (1024, 10000, 20000, 30000, len(data)) if seen < k <= len(data))
    target = next(milestones, None)
    torch.cuda.reset_peak_memory_stats()
    for update, batch in enumerate(batches(data), 1):
        if update <= completed:
            continue
        opt.zero_grad(set_to_none=True)
        scale = sum(r["weight"] for r in batch)
        value = torch.zeros((), device="cuda")
        for i in range(0, len(batch), MICRO):
            partial = loss(model, tok.pad_token_id, batch[i:i+MICRO]) / scale
            partial.backward()
            value += partial.detach()
        torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
        opt.step()
        seen += len(batch)
        if update % 16 == 0 or update == 1:
            print(json.dumps({"seen": seen, "update": update, "distillation_loss": value.item(),
                              "seconds": round(time.monotonic()-started, 1)}), flush=True)
        if target is not None and seen >= target:
            checkpoint = f"adapter_{seen}.pt"
            save_adapter(model, args, output/checkpoint)
            evaluate(checkpoint)
            temp = progress.with_suffix(".tmp")
            torch.save({"seen": seen, "updates": update, "checkpoint": checkpoint, "history": history,
                        "data_sha256": manifest["train_sha256"], "optimizer": opt.state_dict()}, temp)
            temp.replace(progress)
            target = next(milestones, None)
    if seen != len(data):
        raise ValueError("Training did not process the full dataset")
    best = max(history, key=lambda x: (x["metrics"]["overall"]["exact"], x["metrics"].get("combat", {}).get("exact", 0)))
    result = {"seen": seen, "baseline": history[0], "best": best, "last": history[-1], "history": history,
              "lr": LR, "batch": BATCH, "microbatch": MICRO, "group_loss_weight": GROUP_WEIGHT,
              "peak_gib": round(torch.cuda.max_memory_allocated()/2**30, 3),
              "seconds": round(time.monotonic()-started, 1)}
    archive(output/"summary.json", result)
    print(json.dumps({k: result[k] for k in ("seen", "best", "seconds")}), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("build", "train"))
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    (build if args.command == "build" else train)(args.smoke)
