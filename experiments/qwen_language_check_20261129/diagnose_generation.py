"""Check whether S1's first-token termination depends on its vocabulary readout."""

import argparse
import copy
import json
from pathlib import Path
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from check_generation import ROOT, configure_cuda, generate, score


@torch.inference_mode()
def first_tokens(model, tokenizer, cases, thinking):
    prompts = [tokenizer.apply_chat_template([{"role": "user", "content": row["prompt"]}],
                                              tokenize=False, add_generation_prompt=True,
                                              enable_thinking=thinking) for row in cases]
    inputs = tokenizer(prompts, padding=True, return_tensors="pt").to("cuda")
    probabilities = model(**inputs, use_cache=False, logits_to_keep=1).logits[:, -1].float().softmax(-1)
    stop = model.generation_config.eos_token_id
    stops = [stop] if isinstance(stop, int) else stop
    p_best, best = probabilities.topk(3, dim=-1)
    return [{"case": row["id"], "stop_probability": float(probabilities[i, stops].sum()),
             "top_3": [{"token": int(token), "text": tokenizer.decode([token], skip_special_tokens=False),
                        "p": prob} for token, prob in zip(best[i].tolist(), p_best[i].tolist())]}
            for i, row in enumerate(cases)]


def group_generate(model, tokenizer, original, floor):
    result = generate(model, tokenizer, original["language_cases"], False, 2197, 100, min_tokens=floor)
    games = original["game_cases"]
    for start in range(0, len(games), 3):
        part = games[start:start + 3]
        sampled = generate(model, tokenizer, part, True, 2197 + start, original["think_budget"], min_tokens=floor)
        for answer, case in zip(sampled, part):
            answer["answer_matches_format_and_choice"] = score(answer, case)
        result.extend(sampled)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Use a fresh output file")
    start = time.perf_counter()
    document = json.loads(args.input.read_text(encoding="utf-8"))
    configure_cuda()
    model_dir = ROOT / "qwen3-0.6b"
    tok = AutoTokenizer.from_pretrained(model_dir, local_files_only=True, padding_side="left")
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(model_dir, local_files_only=True, dtype=torch.bfloat16,
                                                 attn_implementation="sdpa").cuda().eval()
    base_head = copy.deepcopy(model.get_output_embeddings()).requires_grad_(False)
    language, games = document["language_cases"], document["game_cases"]
    logits = {"original": first_tokens(model, tok, language, False) + first_tokens(model, tok, games, True)}
    weights = torch.load(Path(document["checkpoint"]), map_location="cpu", weights_only=True)
    backbone = {k.removeprefix("backbone."): v for k, v in weights["state"].items() if k.startswith("backbone.")}
    model.model.load_state_dict(backbone, strict=True)
    model.tie_weights()
    assert torch.equal(model.model.norm.weight.detach().cpu(), backbone["norm.weight"])
    assert torch.equal(model.get_input_embeddings().weight[:1024].detach().cpu(),
                       backbone["embed_tokens.weight"][:1024])
    del weights, backbone
    logits["distilled-S1"] = first_tokens(model, tok, language, False) + first_tokens(model, tok, games, True)
    decoded = {"distilled-S1-min-32": group_generate(model, tok, document, 32)}
    model.set_output_embeddings(base_head)
    assert model.get_input_embeddings().weight.data_ptr() != model.get_output_embeddings().weight.data_ptr()
    logits["distilled-S1-original-output-head"] = (
        first_tokens(model, tok, language, False) + first_tokens(model, tok, games, True))
    decoded["distilled-S1-original-output-head"] = group_generate(model, tok, document, 0)
    with args.output.open("x", encoding="utf-8") as handle:
        json.dump({"first_token": logits, "outputs": decoded,
                   "seconds": round(time.perf_counter() - start, 2)}, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    for variant, rows in logits.items():
        print(variant, [(row["case"], round(row["stop_probability"], 4)) for row in rows], flush=True)
    for variant, rows in decoded.items():
        print(variant, [(row["case"], row["tokens"], row.get("answer_matches_format_and_choice"))
                        for row in rows], flush=True)


if __name__ == "__main__":
    main()
