"""Export archived 20K validation replies and recover the original candidate permutation."""

from collections import Counter
import gzip
import hashlib
import json
import math
from pathlib import Path
import random
import shutil
import sys

from transformers import AutoTokenizer, __version__ as transformers_version


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
EXPERIMENT = ROOT / "defect_qwen4b_lora_20261130_20k"
sys.path.insert(0, str(EXPERIMENT))
import build_sft_20k as builder
from play_base import SYSTEM, action_labels, choose_action
from train_sft import chat


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def dump(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2) + "\n",
                    encoding="utf-8")


def digest(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


class RecordedShuffle(random.Random):
    """Observe random.shuffle inside make_row without changing its RNG calls."""
    def __init__(self, seed):
        super().__init__(seed)
        self.capture = None

    def shuffle(self, items):
        super().shuffle(items)
        if self.capture is not None:
            self.capture.append(tuple(items))


def reproduce_dev(tokenizer, renderer, logged):
    source = read_json(builder.SOURCE / "summary.json")
    old = read_json(builder.PREVIOUS / "sft_data/manifest.json")
    seeds = sorted(run["seed"] for run in source["runs"] if run["termination"] == "done" and not run["stochastic"])
    rng = RecordedShuffle(304620)
    rng.shuffle(seeds)
    excluded = set(old["train_seeds"]) | set(old["dev_seeds"])
    dev_seeds = [seed for seed in seeds if seed not in excluded][:48]
    groups = {**builder.COMBAT_TARGETS, **builder.MACRO_TARGETS}
    quotas = {name: total // 20 for name, total in groups.items()}
    for first, families in (("play", builder.COMBAT_TARGETS), ("card_take", builder.MACRO_TARGETS)):
        quotas[first] += 500 - sum(quotas[name] for name in families)
    trace = {}
    original = builder.make_row

    def record(candidate, name, renderer, tokenizer, labels, sampler, seen):
        sampler.capture = []
        try:
            row = original(candidate, name, renderer, tokenizer, labels, sampler, seen)
            permutations = sampler.capture
        finally:
            sampler.capture = None
        if row and row["id"] in logged:
            if len(permutations) != 1 or len(permutations[0]) != len(candidate[2]["c"]):
                raise ValueError(f"Cannot prove original candidate permutation for {row['id']}")
            trace[row["id"]] = (candidate[2], permutations[0])
        return row

    builder.make_row = record
    try:
        reconstructed = builder.build(dev_seeds, quotas, renderer, tokenizer,
                                      list(action_labels(tokenizer)), rng, set())
    finally:
        builder.make_row = original
    return reconstructed, trace


def raw_reason(text):
    start = "Reason: "
    reason, separator, label = text.rpartition("\nAction: ")
    if not separator or not reason.startswith(start):
        raise ValueError(f"Unexpected historical reply format: {text!r}")
    return reason[len(start):], label


def describe_effects(raw, action, renderer, prompt_rules, event_text):
    kind, source, target, action_key, f0, f1, f2 = action
    hand = {(c, u): {"Damage": damage, "Block": block}
            for c, u, _, _, damage, block in raw.get("hand", [])}
    entities = []
    rules = []

    def include(entity, role, text):
        if text:
            source = "prompt_rule" if text in prompt_rules else "static_reference"
            item = {"role": role, "entity": entity, "text": text, "source": source}
            if item not in rules:
                rules.append(item)

    for role, obj in (("source", source), ("target", target)):
        if not obj:
            continue
        obj_kind, entity, zone, extra = obj
        key = renderer.vocab[entity]["key"]
        name = renderer.renderer.entity(obj)
        entities.append({"role": role, "key": key, "display": name, "raw_entity": obj})
        if obj_kind == 4:
            include(key, role, renderer.card_effect(entity, extra, hand))
        elif obj_kind in (5, 6):
            text = renderer.renderer.rules.get(entity)
            include(key, role, f"{renderer.renderer.name(entity)}: {text}" if text else None)
        elif obj_kind == 9 and isinstance(extra, list):
            relic = extra[1]
            if relic:
                text = renderer.renderer.rules.get(relic)
                include(renderer.vocab[relic]["key"], f"{role}_relic",
                        f"{renderer.renderer.name(relic)}: {text}" if text else None)
            text_key = key.removeprefix("EVENTOPT:")
            description = event_text.get(text_key.removesuffix(".title") + ".description")
            if description:
                rules.append({"role": role, "entity": key, "text": description, "source": "event_localization_raw"})

    parameters = {}
    if kind == 14:
        parameters["price_gold"] = f0
    if kind == 1 and raw.get("pl", {}).get("et"):
        frost, hp_loss = raw["pl"]["et"][:2]
        parameters["original_end_turn_forecast"] = {"frost_block": frost, "hp_loss": hp_loss}
    if kind == 2 and source and source[0] == 4:
        entity, upgrade = source[1], source[3]
        parameters["matching_hand_entries"] = [
            {"cost": cost, "playable": bool(ok), "damage": damage, "block": block}
            for card, up, cost, ok, damage, block in raw.get("hand", [])
            if (card, up) == (entity, upgrade)]
    if kind == 15 and raw.get("rt"):
        parameters["map_route_summary_is_in_action_text"] = True
    return {"rules": rules, "parameters": parameters}, entities


def main():
    folder = HERE / "qwen4b_20k_attribution_256"
    folder.mkdir()
    code = folder / "code"
    code.mkdir()
    archive_src = EXPERIMENT / "sft_run"
    validation_log = archive_src / "decision_generations.json"
    generated = read_json(validation_log)
    logged = {row["id"]: row for row in generated}
    if len(generated) != 256 or len(logged) != 256:
        raise ValueError("Expected the original 256 generations")
    with gzip.open(EXPERIMENT / "sft_data/dev.jsonl.gz", "rt", encoding="utf-8") as handle:
        original_dev = list(map(json.loads, handle))
    original_selection = [r for phase in ("combat", "macro")
                          for r in [s for s in original_dev if s["phase"] == phase][:128]]
    assert [r["id"] for r in original_selection] == [r["id"] for r in generated]
    manifest = read_json(EXPERIMENT / "sft_data/manifest.json")
    assert {r["seed"] for r in original_selection}.isdisjoint(manifest["train_seeds"])

    model = EXPERIMENT / "model"
    tokenizer = AutoTokenizer.from_pretrained(model, local_files_only=True, padding_side="left")
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    localization = EXPERIMENT / "game/res/localization/eng"
    vocab = read_json(builder.SOURCE / "vocab.json")
    renderer = builder.StrategyRenderer(vocab, localization, ROOT / "qwen_transfer_20261128/card_variables.json")
    event_text = json.loads((localization / "events.json").read_text(encoding="utf-8-sig"))
    reconstructed, trace = reproduce_dev(tokenizer, renderer, logged)
    # The writer serialized Python tuples (for example picked_roles) as JSON arrays.
    persisted = json.loads(json.dumps(reconstructed, ensure_ascii=False, allow_nan=False))
    if persisted != original_dev or set(trace) != set(logged):
        differences = [(a["id"], b["id"], sorted(k for k in set(a) | set(b) if a.get(k) != b.get(k)))
                       for a, b in zip(persisted, original_dev) if a != b]
        raise ValueError(f"Validation reconstruction differs: {differences[:5]}. "
                         f"Lengths {len(persisted)} vs {len(original_dev)}. Missing captured IDs {sorted(set(logged) - set(trace))[:5]}.")

    counts = Counter()
    with (folder / "validation_256.jsonl").open("x", encoding="utf-8", newline="\n") as handle:
        for row, generation in zip(original_selection, generated):
            identifier = row["id"]
            raw, permutation = trace[identifier]
            user_prompt = row["prompt"]
            context, option_lines = user_prompt.rsplit("\n\nLegal moves:\n", 1)
            _, marker, extra_rules = context.partition("\n\nRelevant rules and card effects:\n")
            prompt_rules = extra_rules.splitlines() if marker else []
            legal = dict(line.split(": ", 1) for line in option_lines.splitlines())
            replay_actions = renderer.render(raw)["actions"]
            teacher_probs = dict(raw["pr"])
            assert set(teacher_probs) == set(permutation) == set(range(len(legal)))
            assert all(math.isfinite(v) and 0 <= v <= 1 for v in teacher_probs.values())
            assert abs(sum(teacher_probs.values()) - 1) <= 1e-5
            full_probs = {}
            selected = {}
            candidates = []
            for (label, text), i in zip(legal.items(), permutation):
                assert text == replay_actions[i]
                action = raw["c"][i]
                effects, entities = describe_effects(raw, action, renderer, prompt_rules, event_text)
                item = {"label": label, "engine_index": i, "action": text}
                candidates.append({**item, "effects": effects, "entities": entities,
                                   "engine_action": action})
                selected[label] = item
                full_probs[label] = teacher_probs[i]
                counts["candidate_actions"] += 1
                counts["candidates_with_prompt_rule"] += any(x["source"] == "prompt_rule" for x in effects["rules"])
                counts["candidates_without_linked_rule"] += not effects["rules"]

            reference_reason, reference_label = raw_reason(row["completion"])
            generated_reason, generated_label = raw_reason(generation["response"])
            parsed_index = choose_action(generation["response"], list(legal))
            if parsed_index is None:
                raise ValueError(f"Archived action invalid for {identifier}")
            parsed = list(legal)[parsed_index]
            assert parsed == generated_label == generation["parsed"]
            assert reference_label == row["gold"] == generation["gold"]
            assert selected[reference_label]["engine_index"] == row["action_index"] == raw["a"]
            assert teacher_probs[raw["a"]] == row["teacher_probability"]
            assert generation["phase"] == row["phase"] and generation["family"] == row["family"]
            full_prompt = chat(tokenizer, user_prompt)
            assert len(tokenizer.encode(full_prompt, add_special_tokens=False)) == row["prompt_tokens"]
            action_match = parsed == reference_label
            equivalent = parsed in row["equivalent"]
            counts["rows"] += 1
            counts[row["phase"]] += 1
            counts["exact_match"] += action_match
            counts["equivalent_match"] += equivalent
            record = {
                "sample_id": identifier, "seed": row["seed"], "step": row["step"],
                "phase": row["phase"], "decision_type": row["family"], "act": row["act"], "floor": row["floor"],
                "prompt": full_prompt, "user_prompt": user_prompt,
                "prompt_messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user_prompt}],
                "prompt_tokens": row["prompt_tokens"], "shared_prompt_rules": prompt_rules,
                "legal_candidates": candidates, "teacher_action": selected[reference_label],
                "teacher_action_probs": full_probs, "reference_reason": reference_reason,
                "reference_completion": row["completion"], "generated_reason": generated_reason,
                "generated_action": selected[parsed], "generated_text": generation["response"],
                "action_match": action_match, "action_match_equivalent": equivalent,
                "teacher_equivalent_labels": row["equivalent"], "reference_evidence": row["evidence"],
            }
            handle.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
    summary = read_json(archive_src / "summary.json")
    assert counts["rows"] == summary["generated_action_n"] == 256
    assert counts["exact_match"] == summary["generated_action_match"] == 169
    assert counts["equivalent_match"] == summary["generated_equivalent_match"] == 177
    assert counts["combat"] == counts["macro"] == 128

    sources = [EXPERIMENT / filename for filename in ("train_sft.py", "play_base.py", "build_sft_20k.py", "deck_strategy.py")]
    sources += [ROOT / "engine_reasoning_sft_20261129/train_reasoning.py",
                ROOT / "defect_qwen4b_lora_20261130/make_sft_data.py",
                ROOT / "qwen_transfer_20261128/compact_rules.py",
                ROOT / "qwen_transfer_20261128/data_transfer.py"]
    for source in sources + [Path(__file__).resolve()]:
        shutil.copyfile(source, code / source.name)
    shutil.copyfile(validation_log, folder / "archived_generations.json")
    shutil.copyfile(archive_src / "summary.json", folder / "archived_run_summary.json")
    shutil.copyfile(model / "generation_config.json", folder / "model_generation_config_original.json")
    dump(folder / "training_format.json", {
        "messages": [{"role": "system", "content": SYSTEM},
                     {"role": "user", "content": "{rendered_user_prompt}"}],
        "tokenizer_chat_template": tokenizer.chat_template,
        "chat_template_overrides": {"add_generation_prompt": True, "enable_thinking": False},
        "completion_template": "Reason: {reference_reason}\nAction: {teacher_label}",
        "tokenization": {"add_special_tokens": False, "prompt_and_completion_encoded_separately": True,
                         "appended_completion_eos_token_id": tokenizer.eos_token_id},
        "label_mask": {"prompt_and_padding": -100, "completion_including_eos": "original token ids",
                       "causal_shift": "hidden[:, :-1] predicts labels[:, 1:]",
                       "training_padding": "right", "attention_mask": "true on prompt and completion"},
        "loss": {"function": "cross_entropy", "per_microbatch_reduction": "sum",
                 "normalizer": "number of completion tokens in the entire gradient accumulation batch",
                 "source": ["code/train_sft.py::encode", "code/train_sft.py::train",
                            "code/train_reasoning.py::batch_tensors", "code/train_reasoning.py::loss_for"]},
    })
    dump(folder / "validation_generation.json", {
        "call_site": "code/train_sft.py::main → generate(game=True)",
        "model": "Qwen/Qwen3-4B",
        "revision": (model / "revision.txt").read_text().strip(),
        "checkpoint": "20K sft_run/adapter.pt",
        "batch_size": 4, "dtype": "bfloat16", "attention_implementation": "sdpa",
        "torch_manual_seed": 37419, "model_eval": True, "inference_mode": True,
        "tokenizer": {"chat_template": True, "enable_thinking": False, "add_generation_prompt": True,
                      "padding_side": "left", "padding": True, "add_special_tokens": False,
                      "pad_token_id": tokenizer.pad_token_id},
        "generate_overrides": {"max_new_tokens": 112, "do_sample": False, "use_cache": True,
                               "pad_token_id": tokenizer.pad_token_id, "temperature": None, "top_p": None, "top_k": None},
        "eos_token_id": read_json(model / "generation_config.json")["eos_token_id"],
        "decode": {"skip_special_tokens": True, "slice_generated_tokens_after_padded_input": True},
        "action_parser": "code/play_base.py::choose_action",
        "constrained_retry": False,
    })
    dump(folder / "export_manifest.json", {
        "counts": counts, "dev_rows_reconstructed_and_verified": len(original_dev),
        "held_out_sample_seeds": sorted({row["seed"] for row in original_selection}),
        "checkpoint_sha256": digest(archive_src / "adapter.pt"),
        "archived_generation_sha256": digest(validation_log),
        "source_dev_sha256": digest(EXPERIMENT / "sft_data/dev.jsonl.gz"),
        "jsonl_sha256": digest(folder / "validation_256.jsonl"),
        "source_code": [{"file": source.name, "project_path": str(source.relative_to(ROOT)),
                         "sha256": digest(source)} for source in sources if source.is_relative_to(ROOT)],
        "tokenizer_runtime_used_to_reconstruct_prompt": transformers_version,
    })
    shutil.copyfile(HERE / "README.md", folder / "README.md")
    print(f"Exported {counts['rows']} original generations and {counts['candidate_actions']} candidate records", flush=True)


if __name__ == "__main__":
    main()
