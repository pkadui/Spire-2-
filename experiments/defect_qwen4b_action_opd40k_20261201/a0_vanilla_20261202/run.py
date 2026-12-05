"""Play the first fixed Ironclad A0 seed with the original Qwen3-4B."""

from argparse import ArgumentParser
import json
from pathlib import Path
import sys

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

WORK = Path(__file__).resolve().parent
EXPERIMENT = WORK.parent
ROOT = EXPERIMENT.parent
sys.path.insert(0, str(EXPERIMENT / "ironclad_zero_shot_20261202"))
import play as ironclad

rollout = ironclad.rollout
MODEL = ROOT / "defect_qwen4b_lora_20261130_20k/model"


@torch.inference_mode()
def predict(model, tokenizer, prompts, options, tokens, *, action_first):
    if not action_first:
        raise ValueError("This baseline only uses direct-action decoding")
    suffix = tokenizer.encode("Action:", add_special_tokens=False)
    inputs = [tokenizer.encode(ironclad.chat(tokenizer, p), add_special_tokens=False) + suffix for p in prompts]
    batch = tokenizer.pad({"input_ids": inputs}, padding=True, return_tensors="pt").to(model.device)
    hidden = model.model(**batch, use_cache=False).last_hidden_state[:, -1]
    scores = model.get_output_embeddings()(hidden)
    return [int(logits[[tokens[label] for label in legal]].argmax())
            for logits, legal in zip(scores, options, strict=True)]


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    original = json.loads((EXPERIMENT / "a0_direct10_20261202/summary.json").read_text(encoding="utf-8"))
    config = original["config"]
    if (config["character"], config["ascension"], config["mode"], config["game_version"]) != (
        "IRONCLAD", 0, "direct", "v0.111.1"
    ):
        raise ValueError("Unexpected A0 comparison settings")
    seed = config["seeds"][0]
    mainline = json.loads((EXPERIMENT / "archive_metadata/MAINLINE.json").read_text(encoding="utf-8"))
    revision = (MODEL / "revision.txt").read_text().strip()
    if revision != mainline["base_revision"]:
        raise ValueError("The base weights do not match the comparison model revision")

    report = WORK / "direct_A0.json"
    if report.exists():
        raise FileExistsError(report)
    ironclad.save(WORK / "config.json", {"seed": seed, "character": "IRONCLAD", "ascension": 0,
                  "mode": "direct", "game_version": config["game_version"], "model": mainline["base_model"],
                  "revision": revision, "adapter": None, "device": "cpu", "dtype": "bfloat16", "threads": args.threads})
    ironclad.WORK, ironclad.SEED = WORK, seed
    rollout.predict = predict
    game = rollout.game_setup()
    tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True, padding_side="left")
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(MODEL, local_files_only=True, dtype=torch.bfloat16,
                                                 attn_implementation="sdpa").eval()
    tokens = rollout.label_tokens(tokenizer, rollout.action_labels(tokenizer))
    ironclad.play("direct", [0], game, tokenizer, model, tokens, None)
    result = json.loads(report.read_text(encoding="utf-8"))
    if not result["replay_verified"] or result["termination"] != "done":
        raise RuntimeError("This game did not reach a verified ending")


if __name__ == "__main__":
    main()
