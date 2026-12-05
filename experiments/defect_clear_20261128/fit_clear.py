"""Continue the pretrained Qwen policy on expanded teacher and student-state data."""

import argparse
import json
from pathlib import Path
import random
import sys
import time

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "qwen_transfer_20261128"))
from transfer_policy import (Encoder, collate, configure_cuda, evaluate, load_rows, make_model,
                             microbatches, save_checkpoint, training_batches)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--init", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--lr", type=float, default=1.5e-5)
    parser.add_argument("--head-lr", type=float, default=1.5e-4)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--microbatch", type=int, default=6)
    parser.add_argument("--max-tokens", type=int, default=4608)
    parser.add_argument("--validate-every", type=int, default=625)
    args = parser.parse_args()
    if min(args.batch, args.microbatch, args.max_tokens, args.validate_every) < 1 or min(args.lr, args.head_lr) <= 0:
        parser.error("Positive training budgets and rates are required")
    args.output.mkdir()
    configure_cuda()
    torch.manual_seed(2197)
    start = time.perf_counter()
    weights = torch.load(args.init, map_location="cpu", weights_only=True)
    if weights["kind"] != "pretrained" or weights["rules"]:
        raise ValueError("Expected the warm-start pretrained Qwen checkpoint with compact state input")
    args.kind = "pretrained"
    args.no_rules = True
    args.max_prefix = weights["max_prefix"]
    model_dir = ROOT / "qwen3-0.6b"
    encoder = Encoder(model_dir, rules=False, max_prefix=args.max_prefix)
    model = make_model(model_dir, args.kind)
    model.load_state_dict(weights["state"])
    del weights
    model.cuda()
    data = {split: encoder.encode(load_rows(args.data / (split + ".jsonl.gz")))
            for split in ("train", "dev", "test")}
    print(json.dumps({"samples": len(data["train"]), "trainable": sum(p.numel() for p in model.parameters())}), flush=True)
    optimizer = torch.optim.AdamW([
        {"params": model.backbone.parameters(), "lr": args.lr},
        {"params": [*model.combat.parameters(), *model.macro.parameters()], "lr": args.head_lr},
    ], fused=True)
    rng = random.Random(2197)
    seen = 0
    running_loss = torch.zeros((), device="cuda")
    history = []
    best = (-1.0, float("-inf"))
    selected = args.output / "best.pt"
    torch.cuda.reset_peak_memory_stats()
    for step, batch in enumerate(training_batches(data["train"], rng, args.batch), 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        for part in microbatches(batch, args.max_tokens, args.microbatch):
            inputs, target, _, _ = collate(part, rng, "cuda")
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model(*inputs)
            loss = -(target * logits.log_softmax(-1)).sum()
            (loss / len(batch)).backward()
            running_loss += loss.detach()
            seen += len(part)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        if step % 125 == 0:
            print(json.dumps({"seen": seen, "train_ce": float(running_loss) / seen,
                              "seconds": round(time.perf_counter() - start, 1)}), flush=True)
        if step % args.validate_every == 0 or seen == len(data["train"]):
            optimizer.zero_grad(set_to_none=True)
            metrics, _ = evaluate(model, data["dev"], args)
            key = metrics["all"]["merged"], -metrics["all"]["kl"]
            if key > best:
                best = key
                save_checkpoint(selected, model, args)
            report = {"seen": seen, "dev": metrics}
            history.append(report)
            print(json.dumps(report), flush=True)
    del optimizer
    peak_gib = torch.cuda.max_memory_allocated() / 1024**3
    model.load_state_dict(torch.load(selected, map_location="cpu", weights_only=True)["state"])
    metrics, _ = evaluate(model, data["test"], args)
    result = {"initial_checkpoint": str(args.init), "samples": seen, "history": history, "test": metrics,
              "seconds": round(time.perf_counter() - start, 1), "peak_gib": round(peak_gib, 3)}
    with (args.output / "summary.json").open("x", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2)
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
