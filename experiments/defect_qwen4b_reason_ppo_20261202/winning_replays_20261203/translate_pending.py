"""Translate nonstandard Reason passages using the locally installed base model."""

import json
from pathlib import Path
import sys

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from replay import rollout

HERE = Path(__file__).resolve().parent
MODEL = HERE.parents[1] / "defect_qwen4b_lora_20261130_20k/model"
INSTRUCTION = ("将下方游戏模型的英文输出翻译成简体中文。只输出翻译，逐句保留原意、数值、卡名、"
               "目标、候选动作字母、重复和前后矛盾。不要解释、增补、改错或总结。句子没说完就保留截断。"
               "这里的 HP 是生命，block 是格挡，energy 是能量，draw 是抽牌，hand size 是手牌数。")
REFINE = ("Translate the English source into Simplified Chinese. Write the entire translation in Chinese. "
          "Preserve every numeric value and repeated clause, even if the source makes no sense. "
          "Do not quote the English, summarize, or explain. Use 生命 for HP, 格挡 for block, 能量 for energy, "
          "抽牌 for draw, 手牌数 for hand size, 抽牌堆 for draw pile. "
          "Example: 'End turn: player block +0, draw pile 6 to 6.' → '结束回合：玩家格挡 +0，抽牌堆 6 → 6。'")


def main():
    refine = "--refine" in sys.argv
    rollout.configure_cuda()
    tok = AutoTokenizer.from_pretrained(MODEL, local_files_only=True, padding_side="left")
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(MODEL, local_files_only=True, dtype=torch.bfloat16,
                                                 attn_implementation="sdpa").cuda().eval()
    source = "translation_second_pending.jsonl" if refine else "translation_pending.jsonl"
    dest_name = "translation_second.jsonl" if refine else "translation_model.jsonl"
    rows = [json.loads(l) for l in (HERE / source).read_text(encoding="utf-8").splitlines()]
    rows.sort(key=lambda r: len(r["text"]))
    with (HERE / dest_name).open("w", encoding="utf-8", buffering=1) as dest:
        with torch.inference_mode():
            for start in range(0, len(rows), 24):
                group = rows[start:start + 24]
                prompts = []
                for row in group:
                    content = f"English source:\n{row['text']}\n\nTranslate into Simplified Chinese now." if refine else row["with_terms"]
                    chat = tok.apply_chat_template(
                        [{"role": "system", "content": REFINE if refine else INSTRUCTION},
                         {"role": "user", "content": content}],
                        tokenize=False, add_generation_prompt=True, enable_thinking=False)
                    prompts.append(chat + ("译文：" if refine else ""))
                batch = tok(prompts, padding=True, return_tensors="pt", add_special_tokens=False).to("cuda")
                out = model.generate(**batch, do_sample=False, temperature=None, top_p=None, top_k=None,
                                     max_new_tokens=384, use_cache=True, pad_token_id=tok.pad_token_id)
                translations = tok.batch_decode(out[:, batch.input_ids.shape[1]:], skip_special_tokens=True,
                                               clean_up_tokenization_spaces=False)
                for row, text in zip(group, translations, strict=True):
                    dest.write(json.dumps({"key": row["key"], "zh": text.strip()}, ensure_ascii=False) + "\n")
                print(start + len(group), "/", len(rows), flush=True)


if __name__ == "__main__":
    main()
