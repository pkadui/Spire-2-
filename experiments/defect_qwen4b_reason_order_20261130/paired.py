"""A paired LoRA experiment with the decision label before or after the same evidence."""
import argparse
from collections import Counter
import json
import random
import re
import sys
import time
from pathlib import Path

from prepare import HERE, OLD, SOURCE, SEED, parts, rows

sys.path.insert(0, str(OLD))
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer
from train_sft import configure_cuda, load_adapter, new_model, save_adapter

MODES = ("reason_first", "action_first")
SYSTEM = ("Play Slay the Spire 2 as the Defect at Ascension 10. Seek a full clear. Use only the visible "
          "state and rules. Situation describes the constraint without picking a move. Compare two legal "
          "alternatives. Payoff explains how their effects interact with the hand, budget, or future "
          "deck; qualify random outcomes. Action is one legal label. Return four lines in order: ")
ORDER = {"reason_first": "Situation, Compare, Payoff, Action.", "action_first": "Action, Situation, Compare, Payoff."}
STAGES = (2048, 8192)
BATCH = 32
MICRO = 2
LIMIT = 256


def dump(path, data):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, ensure_ascii=False, indent=2))
    temp.replace(path)


def tokenizer():
    tok = AutoTokenizer.from_pretrained(OLD / "model", local_files_only=True, padding_side="left")
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    return tok


def chat(tok, row, mode):
    return tok.apply_chat_template([{"role":"system","content":SYSTEM + ORDER[mode]},
                                    {"role":"user","content":row["prompt"]}],
                                   tokenize=False, add_generation_prompt=True, enable_thinking=False)


def encode(tok, row, mode):
    context = tok.encode(chat(tok, row, mode), add_special_tokens=False)
    action = "Action: " + row["gold"]
    target = (row["evidence"] + "\n" + action if mode == "reason_first" else action + "\n" + row["evidence"])
    start = target.index(action) + len("Action: ")
    completion = tok(target, return_offsets_mapping=True, add_special_tokens=False)
    action_indices = [i for i,(a,b) in enumerate(completion.offset_mapping) if b > start and a < start+len(row["gold"])]
    if len(action_indices) != 1 or tok.decode([completion.input_ids[action_indices[0]]]).strip() != row["gold"]:
        raise ValueError(f"Action span mismatch for {row['id']}")
    full = context + completion.input_ids + [tok.eos_token_id]
    if len(full) > 2048 or len(completion.input_ids) + 1 > LIMIT:
        raise ValueError(f"Budget exceeded for {row['id']}: {len(full)}, {len(completion.input_ids)+1}")
    return full, len(context), len(context) + action_indices[0]


def losses(model, encoded, pad):
    # Score only completion positions; distinguish the one chosen label from all other target tokens.
    width = max(len(seq) for seq,_,_ in encoded)
    ids = torch.full((len(encoded),width), pad, dtype=torch.long)
    attn = torch.zeros_like(ids, dtype=torch.bool)
    target = torch.zeros_like(attn)
    action = torch.zeros_like(attn)
    for i,(seq,context,choice) in enumerate(encoded):
        ids[i,:len(seq)] = torch.tensor(seq)
        attn[i,:len(seq)] = True
        target[i,context:len(seq)] = True
        action[i,choice] = True
    ids, attn, target, action = (t.cuda() for t in (ids,attn,target,action))
    keep = target[:,1:]
    hidden = model.model(input_ids=ids, attention_mask=attn, use_cache=False).last_hidden_state
    logits = model.get_output_embeddings()(hidden[:,:-1][keep])
    ce = F.cross_entropy(logits.float(), ids[:,1:][keep], reduction="none")
    is_action = action[:,1:][keep]
    return ce[is_action].sum(), ce[~is_action].sum()


def ck_path(mode, seen):
    return HERE / mode / f"adapter_{seen}.pt"


def prepare_cache(tok):
    data = list(rows(HERE / "train.jsonl.gz"))
    report = json.loads((HERE / "data_report.json").read_text())
    if len(data) != STAGES[-1] or report["train"].get("teacher_in_pair") != len(data):
        raise ValueError("Unexpected training set size")
    for mode in MODES:
        encoded = [encode(tok, r, mode) for r in data]
        # Identical batch membership and order. Group nearby lengths within a shuffled 384-row block.
        if mode == MODES[0]:
            order = []
            rng = random.Random(SEED)
            for i in range(0, len(data), 384):
                block = sorted(range(i,min(len(data),i+384)), key=lambda j: len(encoded[j][0]))
                batches = [block[j:j+BATCH] for j in range(0,len(block),BATCH)]
                rng.shuffle(batches)
                order.extend(j for batch in batches for j in batch)
        torch.save([encoded[i] for i in order], HERE / f"{mode}.tokens.pt")
        print(mode, "max sequence", max(len(e[0]) for e in encoded),
              "max completion", max(len(e[0])-e[1] for e in encoded), flush=True)
    dump(HERE / "order.json", [data[j]["id"] for j in order])


def fit(tok, args):
    mode, stop = args.mode, args.stop
    previous = 0 if stop == STAGES[0] else STAGES[0]
    folder = HERE / mode
    folder.mkdir(exist_ok=True)
    if ck_path(mode, stop).exists():
        return
    source = HERE / "initial.pt" if previous == 0 else ck_path(mode, previous)
    model = load_adapter(new_model(), source, training=True, rank=args.rank)
    model.train()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant":False})
    parameters = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(parameters, lr=3e-5, fused=True)
    if previous:
        optimizer.load_state_dict(torch.load(folder / f"optimizer_{previous}.pt",map_location="cpu",weights_only=True))
    data = torch.load(HERE / f"{mode}.tokens.pt", weights_only=True)
    start = time.monotonic()
    for i in range(previous, stop, BATCH):
        batch = data[i:i+BATCH]
        count = sum(len(seq)-ctx-1 for seq,ctx,_ in batch)
        optimizer.zero_grad(set_to_none=True)
        sums = torch.zeros(2, device="cuda")
        for j in range(0, len(batch), MICRO):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                action, other = losses(model, batch[j:j+MICRO], tok.pad_token_id)
                loss = action / len(batch) + 0.25 * other / count
            loss.backward()
            sums += torch.stack([action.detach()/len(batch),other.detach()/count])
        torch.nn.utils.clip_grad_norm_(parameters, 1.0, error_if_nonfinite=True)
        optimizer.step()
        seen = i+len(batch)
        if seen % 256 == 0:
            print(json.dumps({"mode":mode,"seen":seen,"action_loss":sums[0].item(),"other_loss":sums[1].item(),
                              "elapsed":round(time.monotonic()-start)}), flush=True)
    if stop != STAGES[-1]:
        tmp = folder / "optimizer.tmp"
        torch.save(optimizer.state_dict(), tmp)
        tmp.replace(folder / f"optimizer_{stop}.pt")
    save_adapter(model,args,ck_path(mode, stop))


def inspect_response(text, legal, mode):
    text = text.strip()
    lines = re.findall(r"(?m)^Action: ([A-Z]{1,2})\s*$", text)
    action = lines[0] if len(lines) == 1 and lines[0] in legal else None
    headings = re.findall(r"(?m)^(Situation|Compare|Payoff|Action):", text)
    order = (["Situation","Compare","Payoff","Action"] if mode == "reason_first" else ["Action","Situation","Compare","Payoff"])
    return action, headings == order


@torch.inference_mode()
def payoff_probe(model, tok, records, folder, stop):
    # Keep the prompt, Situation and Compare fixed. Replace only the model's own Payoff line.
    # Score legal labels identically in both conditions, with no gold text in either prefix.
    ready = []
    for r in records:
        match = re.fullmatch(r"(Situation:[^\n]+\nCompare:[^\n]+\n)(Payoff:[^\n]+)\nAction: [A-Z]{1,2}",
                             r["text"].strip())
        if match:
            ready.append((r, match[1], match[2]))
    tests = []
    rng = random.Random(SEED)
    for r, start, own in ready:
        peers = [(s, line) for s, _, line in ready
                 if s["seed"] != r["seed"] and s["phase"] == r["phase"] and line != own]
        if not peers:
            continue
        peer, other = rng.choice(peers)
        for name, payoff in (("own",own),("swapped",other)):
            texts = chat(tok,r,"reason_first") + start + payoff + "\nAction:"
            tests.append((name,r,texts,peer["id"]))
    outputs = {}
    for i in range(0,len(tests),8):
        batch = tests[i:i+8]
        inputs = tok([text for _,_,text,_ in batch],padding=True,return_tensors="pt",
                     add_special_tokens=False).to("cuda")
        h = model.model(**inputs,use_cache=False).last_hidden_state[:,-1]
        logits = model.get_output_embeddings()(h)
        for (name,r,_,peer),scores in zip(batch,logits):
            labels = list(parts(r["prompt"])[2])
            pref = tok.encode("Action:",add_special_tokens=False)
            ids = [tok.encode("Action: "+k,add_special_tokens=False) for k in labels]
            if any(x[:-1] != pref for x in ids):
                raise ValueError("Candidate is not one token at the action boundary")
            chosen = labels[scores[[x[-1] for x in ids]].argmax().item()]
            record = outputs.setdefault(r["id"],{"id":r["id"],"seed":r["seed"],"gold":r["gold"],"donor":peer})
            record[name] = chosen
    items = list(outputs.values())
    dump(folder / f"payoff_probe_{stop}.json", {"total_dev":len(records),"eligible":len(items),
         "own_correct":sum(r["own"]==r["gold"] for r in items),
         "swapped_correct":sum(r["swapped"]==r["gold"] for r in items),
         "changed":sum(r["swapped"]!=r["own"] for r in items),"items":items})


@torch.inference_mode()
def evaluate(tok, args):
    mode, stop = args.mode, args.stop
    folder = HERE / mode
    data = list(rows(HERE / "dev.jsonl.gz"))
    # Same nested validation slice for both arms, 32 per phase at the early milestone.
    if stop == STAGES[0]:
        data = [r for phase in ("combat","macro") for r in [x for x in data if x["phase"]==phase][:32]]
    model = load_adapter(new_model(), ck_path(mode,stop))
    metrics = {}
    records = []
    for i in range(0,len(data),8):
        batch = data[i:i+8]
        inputs = tok([chat(tok,r,mode) for r in batch], padding=True, add_special_tokens=False,
                     return_tensors="pt").to("cuda")
        generated = model.generate(**inputs, do_sample=False, max_new_tokens=LIMIT, use_cache=True,
                                   pad_token_id=tok.pad_token_id, temperature=None, top_p=None, top_k=None)
        texts = tok.batch_decode(generated[:,inputs.input_ids.size(1):],skip_special_tokens=True)
        for r,t in zip(batch,texts):
            action, form = inspect_response(t, parts(r["prompt"])[2], mode)
            exact = action == r["gold"]
            equivalent = action in r["equivalent"]
            for k in ("overall",r["phase"],r["family"]):
                m = metrics.setdefault(k,Counter())
                m.update(n=1, valid=int(action is not None), exact=int(exact), equivalent=int(equivalent), format=int(form))
            records.append({**r,"text":t,"action":action,"exact":exact,"equivalent_match":equivalent,"format":form})
    dump(folder / f"generations_{stop}.json", records)
    if mode == "reason_first":
        payoff_probe(model, tok, records, folder, stop)
    dump(folder / f"validation_{stop}.json", metrics)
    print(json.dumps(metrics), flush=True)


def compare(stop):
    left, right = [json.loads((HERE/m/f"generations_{stop}.json").read_text()) for m in MODES]
    if [r["id"] for r in left] != [r["id"] for r in right]:
        raise ValueError("Validation IDs differ")
    by_seed = {}
    for a,b in zip(left,right):
        by_seed.setdefault(a["seed"],[]).append(int(a["exact"])-int(b["exact"]))
    rng = random.Random(SEED)
    groups = list(by_seed.values())
    diffs = []
    for _ in range(5000):
        boot = rng.choices(groups,k=len(groups))
        diffs.append(sum(sum(g) for g in boot)/sum(map(len,boot)))
    diffs.sort()
    dump(HERE/f"comparison_{stop}.json", {"n":len(left),"seeds":len(groups),
         "reason_first_only":sum(a["exact"] and not b["exact"] for a,b in zip(left,right)),
         "action_first_only":sum(b["exact"] and not a["exact"] for a,b in zip(left,right)),
         "paired_difference":sum(map(sum,groups))/len(left),"seed_bootstrap_95":[diffs[125],diffs[4874]]})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("task",choices=("cache","fit","evaluate","compare"))
    parser.add_argument("--mode", choices=MODES, default=MODES[0])
    parser.add_argument("--stop", type=int, choices=STAGES, default=STAGES[-1])
    args = parser.parse_args()
    args.rank = 8
    if args.task == "cache":
        prepare_cache(tokenizer())
    elif args.task == "compare":
        compare(args.stop)
    else:
        configure_cuda()
        torch.manual_seed(SEED)
        (fit if args.task == "fit" else evaluate)(tokenizer(),args)


if __name__ == "__main__":
    main()
