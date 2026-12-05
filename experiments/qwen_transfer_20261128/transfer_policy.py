"""Train and evaluate a policy that scores all legal actions in one encoded decision."""

import argparse
from collections import defaultdict
import gzip
import json
from pathlib import Path
import random
import time

import torch
from torch import nn
from transformers import AutoConfig, AutoModel, AutoTokenizer, Qwen3Config


SMALL_VOCAB = 16384


def configure_cuda():
    # Match the working NanoJev setup on hosts where optional CUDA Triton overrides
    # cannot link against the driver. The PyTorch CUDA implementations remain available.
    try:
        from torch._native import triton_utils
    except ImportError:
        pass
    else:
        triton_utils.deregister_op_overrides()
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("A BF16-capable CUDA device is required by this experiment")
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")


class Policy(nn.Module):
    def __init__(self, backbone):
        super().__init__()
        self.backbone = backbone
        width = backbone.config.hidden_size
        self.combat = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 128), nn.GELU(), nn.Linear(128, 1))
        self.macro = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 128), nn.GELU(), nn.Linear(128, 1))

    def forward(self, ids, attention, positions, is_combat, legal):
        h = self.backbone(input_ids=ids, attention_mask=attention, use_cache=False).last_hidden_state
        candidate = h.gather(1, positions.unsqueeze(-1).expand(-1, -1, h.shape[-1]))
        logits = torch.where(is_combat[:, None], self.combat(candidate).squeeze(-1), self.macro(candidate).squeeze(-1))
        return logits.float().masked_fill(~legal, torch.finfo(torch.float32).min)


def make_model(model_dir, kind, pretrained=False, head_seed=18):
    if kind == "small":
        config = Qwen3Config(vocab_size=SMALL_VOCAB, hidden_size=192, intermediate_size=512,
                            num_hidden_layers=4, num_attention_heads=3, num_key_value_heads=1,
                            head_dim=64, bos_token_id=1, eos_token_id=2, max_position_embeddings=4096)
        backbone = AutoModel.from_config(config, attn_implementation="sdpa")
    elif pretrained:
        backbone = AutoModel.from_pretrained(model_dir, local_files_only=True, attn_implementation="sdpa",
                                             dtype=torch.float32)
    else:
        config = AutoConfig.from_pretrained(model_dir, local_files_only=True)
        backbone = AutoModel.from_config(config, attn_implementation="sdpa", dtype=torch.float32)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(head_seed)
        return Policy(backbone)


class Encoder:
    def __init__(self, model_dir, *, rules=True, max_prefix=768, kind="pretrained"):
        self.tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
        self.rules = rules
        self.max_prefix = max_prefix
        self.vocab_limit = SMALL_VOCAB if kind == "small" else None

    def encode(self, rows):
        texts = []
        for row in rows:
            prefix = f"Choose a legal action in Slay the Spire 2.\n{row['state']}"
            if self.rules and row["rules"]:
                prefix += "\nRules: " + " | ".join(row["rules"])
            texts.append(prefix + "\nLegal actions:\n")
        prefixes = self.tokenizer(texts, add_special_tokens=False, verbose=False)["input_ids"]
        actions = self.tokenizer(["Action: " + action for row in rows for action in row["actions"]],
                                 add_special_tokens=False, verbose=False)["input_ids"]
        cursor = 0
        encoded = []
        for row, prefix in zip(rows, prefixes):
            clipped = len(prefix) > self.max_prefix
            prefix = prefix[:self.max_prefix]
            stop = cursor + len(row["actions"])
            paths = [tokens + [self.tokenizer.eos_token_id] for tokens in actions[cursor:stop]]
            cursor = stop
            if self.vocab_limit:
                prefix = [token % self.vocab_limit for token in prefix]
                paths = [[token % self.vocab_limit for token in path] for path in paths]
            length = len(prefix) + sum(map(len, paths))
            if length > 4096:
                raise ValueError(f"Decision too long for the small model: {length} tokens")
            batch_key = row.get("batch_key", len(row["state"]) + sum(map(len, row["rules"])) + sum(map(len, row["actions"])))
            encoded.append({**row, "prefix": prefix, "paths": paths, "length": length, "clipped": clipped,
                            "batch_key": batch_key})
        return encoded


def load_rows(path, limit=None):
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        result = []
        for line in handle:
            result.append(json.loads(line))
            if len(result) == limit:
                break
        if limit is not None and limit != len(result):
            raise ValueError(f"Expected {limit} rows, found {len(result)} in {path}")
        return result


def collate(rows, rng, device):
    ids = torch.zeros((len(rows), max(row["length"] for row in rows)), dtype=torch.long)
    attention = torch.zeros_like(ids, dtype=torch.bool)
    positions = torch.zeros((len(rows), max(len(row["paths"]) for row in rows)), dtype=torch.long)
    legal = torch.zeros_like(positions, dtype=torch.bool)
    target = torch.zeros_like(positions, dtype=torch.float32)
    classes = torch.zeros_like(positions)
    permutations = []
    for i, row in enumerate(rows):
        order = list(range(len(row["paths"])))
        rng.shuffle(order)
        seq = row["prefix"].copy()
        ends = []
        for j in order:
            seq.extend(row["paths"][j])
            ends.append(len(seq) - 1)
        n = len(order)
        ids[i, :len(seq)] = torch.tensor(seq)
        attention[i, :len(seq)] = True
        positions[i, :n] = torch.tensor(ends)
        legal[i, :n] = True
        target[i, :n] = torch.tensor([row["p"][j] for j in order])
        classes[i, :n] = torch.tensor([row["classes"][j] for j in order])
        permutations.append(order)
    is_combat = torch.tensor([row["combat"] for row in rows])
    inputs = tuple(tensor.to(device) for tensor in (ids, attention, positions, is_combat, legal))
    return inputs, target.to(device), classes, permutations


def microbatches(rows, token_budget, microbatch):
    pending = []
    longest = 0
    for row in rows:
        size = max(longest, row["length"])
        if pending and (len(pending) >= microbatch or size * (len(pending) + 1) > token_budget):
            yield pending
            pending, longest = [], 0
        pending.append(row)
        longest = max(longest, row["length"])
    if pending:
        yield pending


def training_batches(rows, rng, size):
    order = rows.copy()
    rng.shuffle(order)
    for start in range(0, len(order), size * 8):
        block = order[start:start + size * 8]
        block.sort(key=lambda row: row["batch_key"])
        batches = [block[i:i + size] for i in range(0, len(block), size)]
        rng.shuffle(batches)
        yield from batches


def grouped_metrics(predictions):
    groups = defaultdict(list)
    for row in predictions:
        groups["all"].append(row)
        groups["combat" if row["combat"] else "macro"].append(row)
        if row["heldout"]:
            groups["heldout"].append(row)
        if row["heldout_option"]:
            groups["heldout_option"].append(row)
        if not row["heldout"]:
            groups["ordinary"].append(row)
    return {group: {"n": len(rows), "seeds": len({row["seed"] for row in rows}),
                    **{field: sum(row[field] for row in rows) / len(rows)
                       for field in ("strict", "merged", "uniform", "first", "kl")}}
            for group, rows in groups.items()}


@torch.inference_mode()
def evaluate(model, rows, args):
    model.eval()
    rng = random.Random(72641)
    predictions = []
    for part in microbatches(sorted(rows, key=lambda row: row["batch_key"]), args.max_tokens, args.microbatch):
        inputs, target, classes, orders = collate(part, rng, "cuda")
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(*inputs)
        logq = logits.log_softmax(-1)
        kl = (target * (target.clamp_min(1e-20).log() - logq)).sum(-1).tolist()
        for row, order, class_ids, p, k in zip(part, orders, classes, logq.exp().tolist(), kl):
            n = len(order)
            raw = order[max(range(n), key=p.__getitem__)]
            totals = [0.0] * n
            for cls, value in zip(class_ids.tolist()[:n], p):
                totals[cls] += value
            chosen_class = max(range(n), key=totals.__getitem__)
            expected = row["classes"][row["gold"]]
            predictions.append({
                **{key: row[key] for key in ("seed", "index", "combat", "heldout", "heldout_option")},
                "strict": raw == row["gold"], "merged": chosen_class == expected,
                "uniform": row["classes"].count(expected) / n, "first": row["classes"][0] == expected, "kl": k,
            })
    return grouped_metrics(predictions), predictions


def save_checkpoint(path, model, args):
    temp = path.with_suffix(".tmp")
    state = {k: v.detach().to(device="cpu", dtype=torch.bfloat16) for k, v in model.state_dict().items()}
    rules_format = "compact" if (args.data / "rules_manifest.json").is_file() else "standard"
    torch.save({"state": state, "kind": args.kind, "rules": not args.no_rules,
                "rules_format": rules_format, "max_prefix": args.max_prefix}, temp)
    temp.replace(path)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--kind", choices=("pretrained", "random", "small"), required=True)
    ap.add_argument("--no-rules", action="store_true")
    ap.add_argument("--samples", type=int, required=True)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--seed", type=int, default=17)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--head-lr", type=float, default=3e-4)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--microbatch", type=int, default=6)
    ap.add_argument("--max-tokens", type=int, default=4608)
    ap.add_argument("--max-prefix", type=int, default=768)
    ap.add_argument("--report-every", type=int, default=25)
    args = ap.parse_args()
    if min(args.samples, args.epochs, args.batch, args.microbatch, args.max_tokens, args.report_every) < 1:
        ap.error("Positive training and evaluation sizes are required")
    args.output.mkdir()
    torch.manual_seed(args.seed)
    configure_cuda()
    encoder = Encoder(args.model, rules=not args.no_rules, max_prefix=args.max_prefix, kind=args.kind)
    train = encoder.encode(load_rows(args.data / "train.jsonl.gz", args.samples))
    dev = encoder.encode(load_rows(args.data / "dev.jsonl.gz"))
    test = encoder.encode(load_rows(args.data / "test.jsonl.gz"))
    model = make_model(args.model, args.kind, pretrained=args.kind == "pretrained", head_seed=args.seed + 1)
    model.to("cuda")
    parameters = sum(p.numel() for p in model.parameters())
    optimizer = torch.optim.AdamW([
        {"params": model.backbone.parameters(), "lr": args.lr},
        {"params": [*model.combat.parameters(), *model.macro.parameters()], "lr": args.head_lr},
    ], fused=True)
    history = []
    peak = 0
    start = time.perf_counter()
    rng = random.Random(args.seed)
    best_metric = (-1.0, float("-inf"))
    checkpoint = args.output / "best.pt"
    torch.cuda.reset_peak_memory_stats()
    for epoch in range(args.epochs):
        model.train()
        sum_loss = torch.zeros((), device="cuda")
        count = 0
        for step, batch in enumerate(training_batches(train, rng, args.batch), 1):
            optimizer.zero_grad(set_to_none=True)
            for part in microbatches(batch, args.max_tokens, args.microbatch):
                inputs, target, _, _ = collate(part, rng, "cuda")
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    logits = model(*inputs)
                loss = -(target * logits.log_softmax(-1)).sum() / len(batch)
                loss.backward()
                sum_loss += loss.detach() * len(batch)
                count += len(part)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            if step % args.report_every == 0:
                print(json.dumps({"epoch": epoch + 1, "seen": count, "train_ce": float(sum_loss) / count,
                                  "seconds": round(time.perf_counter() - start, 2)}), flush=True)
        optimizer.zero_grad(set_to_none=True)
        loss_value = float(sum_loss) / count
        dev_metrics, _ = evaluate(model, dev, args)
        metric = (dev_metrics["all"]["merged"], -dev_metrics["all"]["kl"])
        if metric > best_metric:
            best_metric = metric
            save_checkpoint(checkpoint, model, args)
        record = {"epoch": epoch + 1, "train_ce": loss_value, "dev": dev_metrics}
        history.append(record)
        print(json.dumps(record), flush=True)
    peak = torch.cuda.max_memory_allocated()
    checkpoint_state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model.load_state_dict(checkpoint_state["state"])
    test_metrics, predictions = evaluate(model, test, args)
    result = {
        "kind": args.kind, "rules": not args.no_rules, "samples": len(train), "epochs": args.epochs,
        "seed": args.seed, "parameters": parameters, "lr": args.lr, "head_lr": args.head_lr,
        "history": history, "test": test_metrics, "seconds": round(time.perf_counter() - start, 2),
        "peak_gib": peak / (1024 ** 3),
        "prefix_truncation": {name: sum(row["clipped"] for row in rows)
                              for name, rows in (("train", train), ("dev", dev), ("test", test))},
    }
    with (args.output / "summary.json").open("x", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2)
    with gzip.open(args.output / "test_predictions.json.gz", "xt", encoding="utf-8") as handle:
        json.dump(predictions, handle)
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
