"""Measure teacher-forced loss by semantic span on Tactical14K, without training."""
import argparse
from collections import Counter
import json
import random
import re
import sys
import time

import torch
import torch.nn.functional as F

from prepare_semantic import SOURCE, WORK, clean_prompt, read_rows, write_rows

TACTICAL = SOURCE.parent
sys.path.insert(0, str(TACTICAL))
import train as training

BASE = training.SOURCE
FINAL = TACTICAL / "run/adapter_14336.pt"
FINAL_SHA = "14ec8224f87b2759f30dc80c5f83048e2661eb92fbc75ff6a3d7ddcab02130b3"
AB_SEED = 721904
SAMPLE = 2048
SMOKE_PER_PHASE = 32
GROUP = {
    "visible_state": "state_restatement",
    "visible_target": "state_restatement",
    "visible_damage": "state_restatement",
    "incoming_sum": "state_inference",
    "lethal_threshold": "state_inference",
    "orb_interaction": "state_inference",
    "draw_probability": "state_inference",
    "candidate_names": "candidate_payoff",
    "other_payoff": "candidate_payoff",
    "move_cost": "candidate_payoff",
    "immediate_after_move": "candidate_payoff",
    "enemy_intent_delta": "candidate_payoff",
    "draw_followup": "candidate_payoff",
    "continuation_plan": "candidate_payoff",
    "observed_turn_result": "candidate_payoff",
    "uncertain_followup": "candidate_payoff",
    "final_label": "final_action",
    "format": "format",
}
NAMES = tuple(GROUP)
GRAMMAR = re.compile(r"Situation: (?P<visible_state>[^\n]+)\nCompare: (?P<candidate_names>[^\n]+)"
                     r"\nPayoff: (?P<other_payoff>[^\n]+)\nAction: (?P<final_label>[A-Z]{1,2})")
PATTERNS = [
    ("incoming_sum",r"Enemy attack intent totals [0-9.]+"),
    ("visible_target",r"target slot \d+ has \d+ HP \+ \d+ block"),
    ("visible_damage",r"listed \d+ damage(?= vs \d+ raw lethal threshold)"),
    ("lethal_threshold",r"vs \d+ raw lethal threshold"),
    ("orb_interaction",r"full slots trigger oldest [^;|.]+ on channel"),
    ("draw_probability",r"with a uniform unknown order, chance to see [^;|.]+? is \d+%"),
    ("move_cost",r"cost \d+ of \d+ energy"),
    ("immediate_after_move",r"immediate block -?\d+, energy -?\d+, projected end-turn HP loss -?\d+(?:\.\d+)?"),
    ("enemy_intent_delta",r"enemy attack intent rises from \d+ to \d+"),
    ("draw_followup",r"listed draw \d+ leaves \d+ energy for playable hits"),
    ("continuation_plan",r"same-turn follow-up [^;|]+"),
    ("observed_turn_result",r"(?:observed end-of-turn HP \d+ from \d+|engine branch finishes the fight)"),
    ("uncertain_followup",r"specific follow-up depends on newly revealed cards or other variable effects"),
]
PATTERNS = [(k,re.compile(v,re.I)) for k,v in PATTERNS]


def spans(row):
    completion = row["evidence"] + "\nAction: " + row["gold"]
    match = GRAMMAR.fullmatch(completion)
    if match is None:
        raise ValueError(f"Unexpected target schema: {row['id']}")
    annotation = [(group,start,end) for group in match.groupdict() for start,end in [match.span(group)]]
    annotation.extend((group,m.start(),m.end()) for group,pat in PATTERNS for m in pat.finditer(completion))
    return completion, annotation


def tag_offsets(text, annotation, offsets):
    roles = [NAMES.index("format")] * len(text)
    for group,start,end in annotation:
        role = NAMES.index(group)
        roles[start:end] = [role] * (end-start)
    tags = []
    for start,end in offsets:
        indices = [i for i in range(start,end) if not text[i].isspace()]
        primary = Counter(roles[i] for i in indices).most_common(1) if indices else []
        role = primary[0][0] if primary else NAMES.index("format")
        tags.append(2*role+int(any(text[i].isdigit() for i in indices)))
    return tags


def record(tok, enemy, row):
    original = enemy.add(row)
    prompt, edits = clean_prompt(row["prompt"], row["phase"])
    cleaned = enemy.add({**row,"prompt":prompt})
    assert cleaned["prompt"].rsplit("\n\nLegal moves:\n",1)[1] == original["prompt"].rsplit("\n\nLegal moves:\n",1)[1], row["id"]
    text, annotation = spans(row)
    response = tok(text,return_offsets_mapping=True,add_special_tokens=False)
    groups = tag_offsets(text,annotation,response.offset_mapping) + [2*NAMES.index("format")]
    truth = response.input_ids + [tok.eos_token_id]
    # Compare directly to the original trainer's tensors, including the gold label position.
    seq, boundary, choice = training.paired.encode(tok,original,training.MODE)
    assert seq[boundary:] == truth and groups[choice-boundary]//2 == NAMES.index("final_label")
    assert sum(x//2 == NAMES.index("final_label") for x in groups) == 1
    clean_context = tok.encode(training.paired.chat(tok,cleaned,training.MODE),add_special_tokens=False)
    assert len(clean_context)+len(truth) <= 2048
    return {"id":row["id"],"phase":row["phase"],"family":row["family"],
            "original":seq[:boundary],"clean":clean_context,"target":truth,"tags":groups,
            "zero_removed":bool(edits["zero_frost_field_removed"])}


def prepare():
    tok = training.paired.tokenizer()
    enemy = training.EnemyRules()
    cache = {}
    report = {}
    for split in ("train","dev"):
        original_rows = list(read_rows(SOURCE/f"{split}.jsonl.gz"))
        rows = [r for r in original_rows if r.get("evidence")]
        cache[split] = [record(tok,enemy,r) for r in rows]
        histogram=Counter(NAMES[g//2] for ex in cache[split] for g in ex["tags"])
        report[split] = {"all_rows":len(original_rows),"with_reference":len(rows),
                         "groups":dict(histogram),"total_target_tokens":sum(histogram.values()),
                         "original_input_tokens":sum(len(x["original"]) for x in cache[split]),
                         "cleaned_input_tokens":sum(len(x["clean"]) for x in cache[split])}
    tmp = WORK/"encoded.tmp"
    torch.save(cache,tmp)
    tmp.replace(WORK/"encoded.pt")
    save(WORK/"mask_audit.json",report)
    print(json.dumps(report),flush=True)


def save(path, value):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    temp.replace(path)


@torch.inference_mode()
def forward_nll(model, pad, batch, variant):
    length = max(len(x[variant])+len(x["target"]) for x in batch)
    ids = torch.full((len(batch),length),pad,dtype=torch.long)
    attention = torch.zeros((len(batch),length),dtype=torch.long)
    tags = torch.full((len(batch),length),-1,dtype=torch.long)
    for row,item in enumerate(batch):
        context = item[variant]
        seq = context + item["target"]
        ids[row,:len(seq)] = torch.tensor(seq)
        attention[row,:len(seq)] = 1
        tags[row,len(context):len(seq)] = torch.tensor(item["tags"])
    ids,attention,tags=(x.cuda() for x in (ids,attention,tags))
    selected=tags[:,1:]>=0
    hidden=model.model(input_ids=ids,attention_mask=attention,use_cache=False).last_hidden_state
    predictors=hidden[:,:-1][selected]
    target=ids[:,1:][selected]
    scorer=model.get_output_embeddings()
    losses=[]
    for start in range(0,len(target),256):
        sl=slice(start,start+256)
        losses.append(F.cross_entropy(scorer(predictors[sl]).float(),target[sl],reduction="none"))
    size=2*len(NAMES)
    index=(torch.arange(len(batch),device="cuda")[:,None]*size+tags[:,1:])[selected]
    counts=torch.bincount(index,minlength=size*len(batch)).reshape(len(batch),size)
    totals=torch.bincount(index,weights=torch.cat(losses),minlength=size*len(batch)).reshape(len(batch),size)
    return counts.cpu().tolist(),totals.cpu().tolist()


def stats(vector, name_fn):
    values = {}
    for index,(count,total) in enumerate(vector):
        if count:
            name = name_fn(index)
            entry = values.setdefault(name,{"tokens":0,"sum_nll":0.0})
            entry["tokens"] += count
            entry["sum_nll"] += total
    for entry in values.values():
        entry["mean_nll"] = round(entry["sum_nll"]/entry["tokens"],6)
    return values


def evaluate(model,pad,data,variant,output):
    data = sorted(data,key=lambda r:len(r[variant])+len(r["target"]))
    tallies = {}
    examples = []
    started = time.monotonic()
    for i in range(0,len(data),8):
        batch=data[i:i+8]
        counts,totals=forward_nll(model,pad,batch,variant)
        for row,ns,ls in zip(batch,counts,totals,strict=True):
            pairs=list(zip(ns,ls))
            views={"overall",row["phase"]}
            views.add("forecast_zero_removed" if row["zero_removed"] else "no_zero_forecast_removal")
            for view in views:
                current=tallies.setdefault(view,[[0,0.0] for _ in pairs])
                for point,(n,l) in zip(current,pairs,strict=True):
                    point[0]+=n
                    point[1]+=l
            examples.append({"id":row["id"],"phase":row["phase"],"zero_removed":row["zero_removed"],
                             "category":stats(pairs,lambda i:GROUP[NAMES[i//2]])})
        if i%1024==0:
            print(json.dumps({"output":output.name,"seen":i+len(batch),"seconds":round(time.monotonic()-started,1)}),flush=True)
    sums={}
    for view,tally in tallies.items():
        sums[view]={"category":stats(tally,lambda i:GROUP[NAMES[i//2]]),
                    "subtype":stats(tally,lambda i:NAMES[i//2]),
                    "subtype_numeric":stats(tally,lambda i:NAMES[i//2]+("_numeric" if i%2 else "_text"))}
    write_rows(output.with_name(output.stem+"_rows.jsonl.gz"),examples)
    save(output,{"variant":variant,"rows":len(data),"statistics":sums,"seconds":round(time.monotonic()-started,1)})
    return sums


def sample(rows,per_phase):
    rng=random.Random(AB_SEED)
    return [item for phase in ("combat","macro")
            for item in rng.sample([r for r in rows if r["phase"]==phase],per_phase)]


def analyze(smoke_only=False):
    training.configure_cuda()
    torch.set_num_threads(2)
    tok = training.paired.tokenizer()
    cache = torch.load(WORK/"encoded.pt",weights_only=True)
    evaluation = WORK/"metrics"
    evaluation.mkdir(exist_ok=True)
    for label,path,sha in (("effects49k",BASE,training.EXPECTED),("tactical14k",FINAL,FINAL_SHA)):
        if training.digest(path) != sha:
            raise ValueError(f"Unexpected checksum for {label}")
        tasks = [("smoke_original",sample(cache["train"],SMOKE_PER_PHASE),"original"),
                 ("train_original",cache["train"],"original"),("dev_original",cache["dev"],"original")]
        if label=="tactical14k":
            subset = sample(cache["train"],SAMPLE//2)
            tasks += [("paired_original",subset,"original"),("paired_clean",subset,"clean"),
                      ("dev_clean",cache["dev"],"clean")]
        if smoke_only:
            tasks = tasks[:1]
        pending = [(tag,rows,variant) for tag,rows,variant in tasks if not (evaluation/f"{label}_{tag}.json").exists()]
        if pending:
            model = training.load_adapter(training.new_model(),path)
            for tag,rows,variant in pending:
                evaluate(model,tok.pad_token_id,rows,variant,evaluation/f"{label}_{tag}.json")
            del model
            torch.cuda.empty_cache()


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task",choices=("prepare","smoke","analyze"))
    args=parser.parse_args()
    if args.task=="prepare":
        prepare()
    else:
        analyze(smoke_only=args.task=="smoke")
