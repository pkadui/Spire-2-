"""Fine-tune Qwen3-4B with an assistant-only loss and separate LoRA weights."""

import argparse
import gzip
import json
from pathlib import Path
import random
import sys
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from play_base import ROOT, SYSTEM, WORK, choose_action, configure_cuda, write_json

sys.path.insert(0, str(ROOT / "engine_reasoning_sft_20261129"))
from train_reasoning import add_lora, loss_for, validation


def chat(tokenizer, prompt, game=True):
    messages = [{"role": "user", "content": prompt}]
    if game:
        messages.insert(0, {"role": "system", "content": SYSTEM})
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)


def load_rows(name):
    with gzip.open(WORK / "sft_data" / f"{name}.jsonl.gz", "rt", encoding="utf-8") as source:
        return list(map(json.loads, source))


def encode(tokenizer, rows):
    results = []
    for row in rows:
        prompt = tokenizer.encode(chat(tokenizer, row["prompt"]), add_special_tokens=False)
        response = tokenizer.encode(row["completion"], add_special_tokens=False) + [tokenizer.eos_token_id]
        if len(prompt) + len(response) > 2048:
            raise ValueError(f"Longer than context budget: {row['id']}")
        results.append((prompt, response))
    return results


def load_adapter(model, source, *, training=False, rank=None):
    adapter = torch.load(source, map_location="cpu", weights_only=True)
    if adapter["model"] != "Qwen/Qwen3-4B" or adapter["revision"] != (WORK / "model/revision.txt").read_text().strip():
        raise ValueError("The adapter expects a different backbone revision")
    if rank is not None and adapter["rank"] != rank:
        raise ValueError("The adapter expects a different LoRA rank")
    add_lora(model, adapter["rank"])
    parameters = {name: param for name, param in model.named_parameters() if param.requires_grad}
    if parameters.keys() != adapter["parameters"].keys():
        raise ValueError("Unexpected LoRA parameter names")
    with torch.no_grad():
        for name, value in adapter["parameters"].items():
            parameters[name].copy_(value)
    # Training autocasts the FP32 adapters. Match that precision for direct generation.
    return model if training else model.bfloat16().eval()


def save_adapter(model, args, path):
    parameters = {k: v.detach().cpu() for k, v in model.named_parameters() if v.requires_grad}
    data = {"rank": args.rank, "model": "Qwen/Qwen3-4B", "revision": (WORK / "model/revision.txt").read_text().strip(),
            "parameters": parameters}
    temp = path.with_suffix(".tmp")
    torch.save(data, temp)
    temp.replace(path)


def new_model():
    return AutoModelForCausalLM.from_pretrained(WORK / "model", local_files_only=True, dtype=torch.bfloat16,
                                                attn_implementation="sdpa").cuda()


@torch.inference_mode()
@torch.autocast("cuda", dtype=torch.bfloat16)
def generate(model, tokenizer, rows, game):
    results = []
    for i in range(0, len(rows), 4):
        batch = rows[i:i+4]
        inputs = tokenizer([chat(tokenizer, row["prompt"], game) for row in batch], padding=True,
                           add_special_tokens=False, return_tensors="pt").to("cuda")
        out = model.generate(**inputs, max_new_tokens=112, do_sample=False, use_cache=True,
                             pad_token_id=tokenizer.pad_token_id, temperature=None, top_p=None, top_k=None)
        for row, answer in zip(batch, tokenizer.batch_decode(out[:, inputs.input_ids.shape[1]:], skip_special_tokens=True)):
            result = {"id": row["id"], "response": answer}
            if game:
                options = [line.split(":", 1)[0] for line in row["prompt"].split("\n\nLegal moves:\n")[-1].splitlines()]
                candidate = choose_action(answer, options)
                result.update(phase=row["phase"], family=row["family"], gold=row["gold"],
                              equivalent=row["equivalent"], parsed=options[candidate] if candidate is not None else None)
            results.append(result)
    return results


def batches(data, size, seed):
    order = data.copy()
    rng = random.Random(seed)
    rng.shuffle(order)
    for i in range(0, len(order), 8 * size):
        block = sorted(order[i:i+8*size], key=lambda x: len(x[0]) + len(x[1]))
        groups = [block[j:j+size] for j in range(0, len(block), size)]
        rng.shuffle(groups)
        yield from groups


def train(model, tokenizer, training, dev, args):
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    parameters = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(parameters, lr=args.lr, fused=True)
    info = {"training_rows": len(training), "dev_rows": len(dev), "rank": args.rank,
            "trainable_parameters": sum(p.numel() for p in parameters), "epochs": args.epochs,
            "max_train_tokens": max(len(p) + len(r) for p, r in training),
            "batch": args.batch, "microbatch": args.microbatch, "lr": args.lr,
            "start_adapter": str(args.init_adapter)}
    print(json.dumps(info), flush=True)
    started = time.perf_counter()
    best = validation(model, dev, args, tokenizer.pad_token_id)
    history = [{"epoch": 0, "dev_loss": best}]
    print(json.dumps(history[-1]), flush=True)
    best = float("inf")
    torch.cuda.reset_peak_memory_stats()
    for epoch in range(1, args.epochs + 1):
        model.train()
        total = torch.zeros((), device="cuda")
        n_tokens = seen = 0
        for batch in batches(training, args.batch, 37419 + epoch):
            optimizer.zero_grad(set_to_none=True)
            count = sum(len(response) for _, response in batch)
            for i in range(0, len(batch), args.microbatch):
                loss = loss_for(model, batch[i:i+args.microbatch], tokenizer.pad_token_id)
                (loss / count).backward()
                total += loss.detach()
            torch.nn.utils.clip_grad_norm_(parameters, 1.0, error_if_nonfinite=True)
            optimizer.step()
            seen += len(batch)
            n_tokens += count
            if seen % 320 == 0:
                print(json.dumps({"epoch": epoch, "examples_seen": seen, "loss": float(total) / n_tokens,
                                  "seconds": round(time.perf_counter() - started, 2)}), flush=True)
        optimizer.zero_grad(set_to_none=True)
        dev_loss = validation(model, dev, args, tokenizer.pad_token_id)
        if dev_loss < best:
            best = dev_loss
            save_adapter(model, args, args.output / "adapter.pt")
        history.append({"epoch": epoch, "train_loss": float(total) / n_tokens, "dev_loss": dev_loss})
        print(json.dumps(history[-1]), flush=True)
    model.gradient_checkpointing_disable()
    return {**info, "history": history, "seconds": round(time.perf_counter() - started, 2),
            "peak_gib": round(torch.cuda.max_memory_allocated() / 2**30, 3)}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--microbatch", type=int, default=2)
    p.add_argument("--rank", type=int, default=8)
    p.add_argument("--lr", type=float, default=5e-5)
    p.add_argument("--init-adapter", type=Path, required=True)
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()
    if args.output.exists() or min(args.epochs, args.batch, args.microbatch, args.rank, args.lr) <= 0:
        p.error("Use a fresh output directory and positive budgets")
    train_rows, dev_rows = load_rows("train"), load_rows("dev")
    if len(train_rows) != 20000 or len(dev_rows) != 1000:
        raise ValueError("Expected 20,000 training decisions and 1,000 validation decisions")
    mini_dev = [r for phase in ("combat", "macro") for r in [s for s in dev_rows if s["phase"] == phase][:128]]
    language = json.loads((ROOT / "engine_reasoning_sft_20261129/cases.json").read_text(encoding="utf-8"))["language_tests"]
    if args.smoke:
        train_rows = [r for phase in ("combat", "macro") for r in [s for s in train_rows if s["phase"] == phase][:16]]
        dev_rows = mini_dev[:4] + mini_dev[-4:]
    args.output.mkdir()
    configure_cuda()
    torch.manual_seed(37419)
    tokenizer = AutoTokenizer.from_pretrained(WORK / "model", local_files_only=True, padding_side="left")
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = new_model()
    load_adapter(model, args.init_adapter, training=True, rank=args.rank)
    start_language = None if args.smoke else generate(model.eval(), tokenizer, language, False)
    start_decisions = None if args.smoke else generate(model, tokenizer, mini_dev, True)
    info = train(model, tokenizer, encode(tokenizer, train_rows), encode(tokenizer, dev_rows), args)
    del model
    torch.cuda.empty_cache()
    model = load_adapter(new_model(), args.output / "adapter.pt")
    decisions = generate(model, tokenizer, dev_rows if args.smoke else mini_dev, True)
    report = {**info, "reloaded": True, "generated_action_match": sum(r["gold"] == r["parsed"] for r in decisions),
              "generated_equivalent_match": sum(r["parsed"] in r["equivalent"] for r in decisions),
              "generated_action_valid": sum(r["parsed"] is not None for r in decisions),
              "generated_action_n": len(decisions)}
    write_json(args.output / "decision_generations.json", decisions)
    if not args.smoke:
        write_json(args.output / "start_decision_generations.json", start_decisions)
        write_json(args.output / "language_generations.json", {"start": start_language, "adapter": generate(model, tokenizer, language, False)})
    write_json(args.output / "summary.json", report)
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
