"""Supervise engine-verified explanations and answers using a Qwen3 LoRA adapter."""

import argparse
from collections import defaultdict
import gzip
import json
from pathlib import Path
import random
import re
import sys
import time

import torch
from torch import nn
from torch.nn import functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer


WORK = Path(__file__).resolve().parent
ROOT = WORK.parent
sys.path.insert(0, str(ROOT / "qwen_transfer_20261128"))
sys.path.insert(0, str(ROOT / "qwen_language_check_20261129"))
from check_generation import generate
from transfer_policy import configure_cuda


TARGETS = {"q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"}


class LoRA(nn.Module):
    def __init__(self, frozen, rank):
        super().__init__()
        self.frozen = frozen
        self.in_proj = nn.Linear(frozen.in_features, rank, bias=False, device=frozen.weight.device)
        self.out_proj = nn.Linear(rank, frozen.out_features, bias=False, device=frozen.weight.device)
        nn.init.zeros_(self.out_proj.weight)
        self.scale = 2.0

    def forward(self, hidden):
        return self.frozen(hidden) + self.out_proj(self.in_proj(hidden)) * self.scale


def add_lora(model, rank):
    model.requires_grad_(False)
    count = 0
    for path, layer in list(model.named_modules()):
        prefix, _, leaf = path.rpartition(".")
        if leaf in TARGETS and isinstance(layer, nn.Linear):
            setattr(model.get_submodule(prefix), leaf, LoRA(layer, rank))
            count += 1
    if count != len(TARGETS) * model.config.num_hidden_layers:
        raise ValueError(f"Unexpected number of LoRA layers {count}")


def prepare(tokenizer, rows):
    data = []
    for row in rows:
        prompt = tokenizer.apply_chat_template([{"role": "user", "content": row["prompt"]}],
                                               tokenize=False, add_generation_prompt=True, enable_thinking=True)
        prefix = tokenizer.encode(prompt, add_special_tokens=False)
        response = tokenizer.encode(row["completion"], add_special_tokens=False) + [tokenizer.eos_token_id]
        if len(prefix) + len(response) > 1024:
            raise ValueError(f"Example exceeds the context limit {row['id']}")
        data.append((prefix, response))
    return data


def batch_tensors(batch, pad):
    max_length = max(len(a) + len(b) for a, b in batch)
    tokens = torch.full((len(batch), max_length), pad, dtype=torch.long)
    labels = torch.full_like(tokens, -100)
    mask = torch.zeros_like(tokens, dtype=torch.bool)
    for i, (prompt, response) in enumerate(batch):
        length = len(prompt) + len(response)
        tokens[i, :length] = torch.tensor(prompt + response)
        labels[i, len(prompt):length] = torch.tensor(response)
        mask[i, :length] = True
    return tokens.cuda(), mask.cuda(), labels.cuda()


def loss_for(model, batch, pad):
    tokens, mask, labels = batch_tensors(batch, pad)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        hidden = model.model(input_ids=tokens, attention_mask=mask, use_cache=False).last_hidden_state[:, :-1]
        targets = labels[:, 1:]
        valid = targets != -100
        logits = model.get_output_embeddings()(hidden[valid])
    return F.cross_entropy(logits.float(), targets[valid], reduction="sum")


@torch.inference_mode()
def validation(model, rows, args, pad):
    model.eval()
    total_loss, total_tokens = 0.0, 0
    for start in range(0, len(rows), args.microbatch):
        chunk = rows[start:start + args.microbatch]
        total_loss += float(loss_for(model, chunk, pad))
        total_tokens += sum(len(response) for _, response in chunk)
    return total_loss / total_tokens


def train(model, tokenizer, groups, args):
    pad = tokenizer.pad_token_id
    data = prepare(tokenizer, groups["TR"])
    dev = prepare(tokenizer, groups["DV"])
    weights = [(name, parameter) for name, parameter in model.named_parameters() if parameter.requires_grad]
    optimizer = torch.optim.AdamW([p for _, p in weights], lr=args.lr, fused=True)
    start = time.perf_counter()
    best_loss = float("inf")
    saved = args.output / "adapter.pt"
    history = []
    print("Training examples", len(data), "LoRA parameters", sum(p.numel() for _, p in weights), flush=True)
    print("Initial dev loss", validation(model, dev, args, pad), flush=True)
    torch.cuda.reset_peak_memory_stats()
    for epoch in range(args.epochs):
        model.train()
        shuffled = data.copy()
        random.Random(1729 + epoch).shuffle(shuffled)
        sum_ce, sum_n = torch.zeros((), device="cuda"), 0
        for offset in range(0, len(shuffled), args.batch):
            batch = shuffled[offset:offset + args.batch]
            count = sum(len(r) for _, r in batch)
            optimizer.zero_grad(set_to_none=True)
            for i in range(0, len(batch), args.microbatch):
                loss = loss_for(model, batch[i:i + args.microbatch], pad)
                (loss / count).backward()
                sum_ce += loss.detach()
            torch.nn.utils.clip_grad_norm_([p for _, p in weights], 1.0, error_if_nonfinite=True)
            optimizer.step()
            sum_n += count
            if ((offset // args.batch) + 1) % 25 == 0:
                print(json.dumps({"epoch": epoch + 1, "examples_seen": min(offset + len(batch), len(shuffled)),
                                  "loss": float(sum_ce) / sum_n, "seconds": time.perf_counter() - start}),
                      flush=True)
        optimizer.zero_grad(set_to_none=True)
        dev_loss = validation(model, dev, args, pad)
        row = {"epoch": epoch + 1, "train_loss": float(sum_ce) / sum_n, "dev_loss": dev_loss,
               "elapsed_seconds": time.perf_counter() - start}
        history.append(row)
        print(json.dumps(row), flush=True)
        if dev_loss < best_loss:
            best_loss = dev_loss
            tmp = saved.with_suffix(".tmp")
            torch.save({"rank": args.rank, "base": "Qwen3-0.6B",
                        "parameters": {name: value.detach().cpu() for name, value in weights}}, tmp)
            tmp.replace(saved)
    selected = torch.load(saved, map_location="cpu", weights_only=True)
    with torch.no_grad():
        for name, param in weights:
            param.copy_(selected["parameters"][name])
    return {"examples": len(data), "history": history, "best_dev_loss": best_loss,
            "peak_gib": torch.cuda.max_memory_allocated() / 1024**3,
            "seconds": time.perf_counter() - start, "parameters": sum(p.numel() for _, p in weights)}


def grade(result, case):
    answer = result["answer"] or ""
    matches = re.findall(r"答案\s*[:：]\s*(平手|[AB])", answer, re.I)
    chosen = matches[-1].upper() if matches else None
    thought = (result["thought"] or "").replace("**", "")
    lines = {}
    for m in re.finditer(r"(?:^|\n)\s*(?:方案\s*)?([AB])\s*[:：]\s*([^\n]+)", thought):
        lines[m.group(1)] = m.group(2)
    evaluations = {}
    for letter in "AB":
        values = []
        for field in case["fields"]:
            parsed = re.search(re.escape(field) + r"\s*[:：为]?\s*(\d+)", lines.get(letter, ""))
            values.append(int(parsed[1]) if parsed else None)
        evaluations[letter] = values
    factual = bool(result["think_closed"]) and evaluations == case["facts"]
    return {"parsed_answer": chosen, "answer_correct": chosen == case["answer"], "parsed_facts": evaluations,
            "facts_correct": factual, "full_correct": factual and chosen == case["answer"]}


def evaluate(model, tokenizer, doc, args, label):
    model.eval()
    samples = {}
    stats = {}
    with torch.autocast("cuda", dtype=torch.bfloat16):
        samples["language"] = generate(model, tokenizer, doc["language_tests"], False, 1729, 100)
        for group in ("FIXED", "TE", "NU", "IC"):
            rows = doc["groups"][group]
            all_outputs = []
            for start in range(0, len(rows), args.eval_batch):
                batch = rows[start:start + args.eval_batch]
                generated = generate(model, tokenizer, batch, True, 2981 + start, args.max_new_tokens)
                for result, case in zip(generated, batch):
                    result.update(family=case["family"], **grade(result, case))
                all_outputs.extend(generated)
            samples[group] = all_outputs
            buckets = defaultdict(list)
            for row in all_outputs:
                buckets["all"].append(row)
                buckets[row["family"]].append(row)
            stats[group] = {name: {"n": len(group_rows),
                                  **{k: sum(bool(x[k]) for x in group_rows) for k in
                                     ("answer_correct", "facts_correct", "full_correct", "think_closed", "at_limit")}}
                            for name, group_rows in buckets.items()}
            print(label, group, json.dumps(stats[group]), flush=True)
    return {"stats": stats, "outputs": samples}


def write_gzip(path, data):
    with gzip.open(path, "xt", encoding="utf-8") as handle:
        json.dump(data, handle, ensure_ascii=False, separators=(",", ":"))
        handle.write("\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--rank", type=int, default=8)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--microbatch", type=int, default=4)
    parser.add_argument("--eval-batch", type=int, default=16)
    parser.add_argument("--max-new-tokens", type=int, default=384)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if min(args.epochs, args.rank, args.batch, args.microbatch, args.eval_batch, args.max_new_tokens) < 1:
        parser.error("Training and generation budgets must be positive")
    if args.output.exists():
        parser.error("Use a fresh output directory")
    args.output.mkdir()
    doc = json.loads(args.data.read_text(encoding="utf-8"))
    configure_cuda()
    torch.manual_seed(1729)
    model_dir = ROOT / "qwen3-0.6b"
    tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True, padding_side="left")
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(model_dir, local_files_only=True, dtype=torch.bfloat16,
                                                 attn_implementation="sdpa").cuda()
    add_lora(model, args.rank)
    fit = train(model, tokenizer, doc["groups"], args)
    if args.smoke:
        print("Training smoke test passed", flush=True)
        return
    sft = evaluate(model, tokenizer, doc, args, "sft")
    write_gzip(args.output / "sft_generations.json.gz", sft)
    del model
    torch.cuda.empty_cache()
    model = AutoModelForCausalLM.from_pretrained(model_dir, local_files_only=True, dtype=torch.bfloat16,
                                                 attn_implementation="sdpa").cuda()
    baseline = evaluate(model, tokenizer, doc, args, "original")
    write_gzip(args.output / "original_generations.json.gz", baseline)
    summary = {"training": fit, "dataset": doc["manifest"], "sft": sft["stats"], "original": baseline["stats"],
               "decoding": {"max_new_tokens": args.max_new_tokens, "temperature": 0.6, "top_p": 0.95, "top_k": 20}}
    with (args.output / "summary.json").open("x", encoding="utf-8") as handle:
        json.dump(summary, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    print("Saved verified experiment outputs", flush=True)


if __name__ == "__main__":
    main()
