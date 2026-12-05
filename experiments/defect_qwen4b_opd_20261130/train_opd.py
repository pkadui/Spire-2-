"""Continue Qwen LoRA SFT with direct supervision of the legal action."""

import argparse
from collections import Counter
import json
from pathlib import Path
import random
import time

import torch
import torch.nn.functional as F
from transformers import AutoTokenizer

from dataset import NEW_TEACHER_ROWS, OLD_ROWS, STUDENT_ROWS, VALIDATION_ROWS, options, rows
from rollout import (ADAPTER, PREVIOUS, WORK, chat, configure_cuda, label_tokens, load_adapter,
                     new_model, write_json)
from train_sft import save_adapter


def encode(tokenizer, data):
    encoded = []
    encode_text = lambda text: tokenizer.encode(text, add_special_tokens=False)
    prefix = encode_text("Action:")
    labels = {label for row in data for label in options(row["prompt"])[1]}
    table = label_tokens(tokenizer, labels)
    for row in data:
        legal = list(options(row["prompt"])[1])
        chosen = legal.index(row["gold"])
        ids = [table[label] for label in legal]
        context = encode_text(chat(tokenizer, row["prompt"])) + prefix
        reason = encode_text("\nReason: " + row["reason"]) + [tokenizer.eos_token_id] if row["reason"] else []
        if len(context) + len(reason) + 1 > 2048:
            raise ValueError(f"Over context budget: {row['id']}")
        match = [label in row["equivalent"] for label in legal]
        assert match[chosen]
        encoded.append((row, context, ids, chosen, match, reason))
    return encoded


def compute(model, batch, pad):
    shape = (len(batch), max(len(ctx) + 1 + len(reason) for _, ctx, _, _, _, reason in batch))
    tokens = torch.full(shape, pad, dtype=torch.long)
    attention = torch.zeros_like(tokens, dtype=torch.bool)
    rationale = torch.full_like(tokens, -100)
    width = max(len(legal) for _, _, legal, _, _, _ in batch)
    candidate = torch.zeros((len(batch), width), dtype=torch.long)
    legal_mask = torch.zeros_like(candidate, dtype=torch.bool)
    equivalent = torch.zeros_like(legal_mask)
    for i, (_, ctx, legal, selected, matching, reason) in enumerate(batch):
        seq = ctx + [legal[selected]] + reason
        tokens[i, :len(seq)] = torch.tensor(seq)
        attention[i, :len(seq)] = True
        rationale[i, len(ctx)+1:len(seq)] = torch.tensor(reason, dtype=torch.long)
        candidate[i, :len(legal)] = torch.tensor(legal)
        legal_mask[i, :len(legal)] = True
        equivalent[i, :len(legal)] = torch.tensor(matching)
    tokens, attention, rationale, candidate, legal_mask, equivalent = [
        tensor.cuda() for tensor in (tokens, attention, rationale, candidate, legal_mask, equivalent)]
    positions = torch.tensor([len(ctx) - 1 for _, ctx, *_ in batch], device="cuda")
    valid = rationale[:, 1:] != -100
    with torch.autocast("cuda", dtype=torch.bfloat16):
        hidden = model.model(input_ids=tokens, attention_mask=attention, use_cache=False).last_hidden_state
        head = model.get_output_embeddings()
        output = head(hidden[torch.arange(len(batch), device="cuda"), positions])
        language = head(hidden[:, :-1][valid]) if valid.any() else None
    logits = output.gather(1, candidate).float().masked_fill(~legal_mask, -torch.inf)
    correct_logits = logits.masked_fill(~equivalent, -torch.inf)
    losses = logits.logsumexp(-1) - correct_logits.logsumexp(-1)
    weights = torch.tensor([r["weight"] for r, *_ in batch], device="cuda")
    action = (weights * losses).sum()
    reason = (F.cross_entropy(language.float(), rationale[:, 1:][valid], reduction="sum")
              if language is not None else action.new_zeros(()))
    return action, reason, logits.argmax(-1)


@torch.inference_mode()
def validate(model, checked, pad, micro):
    model.eval()
    count = Counter()
    correct = Counter()
    exact = Counter()
    for i in range(0, len(checked), micro):
        batch = checked[i:i+micro]
        _, _, prediction = compute(model, batch, pad)
        for (row, _, _, gold, matching, _), choice in zip(batch, prediction.tolist()):
            for group in {"overall", row["phase"], row["family"]}:
                count[group] += 1
                exact[group] += choice == gold
                correct[group] += matching[choice]
    return {group: {"n": n, "exact": exact[group], "equivalent": correct[group]} for group, n in count.items()}


def batches(rows, size):
    order = rows.copy()
    rng = random.Random(610284)
    rng.shuffle(order)
    for i in range(0, len(order), 12 * size):
        block = sorted(order[i:i+12*size], key=lambda r: len(r[1]) + len(r[-1]))
        groups = [block[j:j+size] for j in range(0, len(block), size)]
        rng.shuffle(groups)
        yield from groups


def run(args):
    configure_cuda()
    torch.manual_seed(610284)
    data = rows(WORK / "train.jsonl.gz")
    validation = rows(WORK / "dev.jsonl.gz")
    expected = OLD_ROWS + NEW_TEACHER_ROWS + STUDENT_ROWS
    assert len(data) == expected and len(validation) == VALIDATION_ROWS
    if args.smoke:
        data, validation = data[:32], validation[:16]
    tokenizer = AutoTokenizer.from_pretrained(PREVIOUS / "model", local_files_only=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    training, checked = encode(tokenizer, data), encode(tokenizer, validation)
    args.output.mkdir()
    model = load_adapter(new_model(), ADAPTER, training=True, rank=args.rank)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=args.lr, fused=True)
    print(json.dumps({"training": len(training), "dev": len(checked), "batch": args.batch,
                      "microbatch": args.microbatch, "reason_weight": args.reason_weight, "lr": args.lr}), flush=True)
    torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    history = [{"examples": 0, "metrics": validate(model, checked, tokenizer.pad_token_id, args.microbatch)}]
    print(json.dumps(history[-1]), flush=True)
    best = float("-inf")
    seen = last_eval = 0
    for batch in batches(training, args.batch):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        total_weight = sum(row["weight"] for row, *_ in batch)
        reason_count = max(1, sum(len(row[-1]) for row in batch))
        total = torch.zeros(2, device="cuda")
        for i in range(0, len(batch), args.microbatch):
            act, reason, _ = compute(model, batch[i:i+args.microbatch], tokenizer.pad_token_id)
            (act / total_weight + args.reason_weight * reason / reason_count).backward()
            total += torch.stack((act.detach()/total_weight, reason.detach()/reason_count))
        torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
        optimizer.step()
        seen += len(batch)
        if seen % 640 == 0:
            print(json.dumps({"seen": seen, "action_loss": float(total[0]), "reason_loss": float(total[1]),
                              "seconds": round(time.perf_counter()-started, 2)}), flush=True)
        if seen == len(training) or seen - last_eval >= args.eval_every:
            last_eval = seen
            metrics = validate(model, checked, tokenizer.pad_token_id, args.microbatch)
            history.append({"examples": seen, "metrics": metrics})
            print(json.dumps(history[-1]), flush=True)
            score = sum(metrics[k]["equivalent"]/metrics[k]["n"] for k in ("combat", "macro") if k in metrics)
            if score > best:
                best = score
                save_adapter(model, args, args.output / "adapter.pt")
    save_adapter(model, args, args.output / "last_adapter.pt")
    result = {"rows": seen, "history": history, "peak_gib": round(torch.cuda.max_memory_allocated()/2**30, 3),
              "seconds": round(time.perf_counter()-started, 2)}
    write_json(args.output / "summary.json", result)
    print(json.dumps({k: v for k, v in result.items() if k != "history"}), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--microbatch", type=int, default=4)
    p.add_argument("--rank", type=int, default=8)
    p.add_argument("--lr", type=float, default=4e-5)
    p.add_argument("--reason-weight", type=float, default=0.25)
    p.add_argument("--eval-every", type=int, default=10000)
    p.add_argument("--smoke", action="store_true")
    run(p.parse_args())
