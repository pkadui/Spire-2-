"""Continue the verified 48.9K adapter with tactical rationale before action."""
import argparse
from collections import Counter
import hashlib
import json
import re
import random
import sys
import time

import torch

from build import WORK, EFFECTS, ORDER, rows, rollout
from data_transfer import rule_text

sys.path.insert(0, str(ORDER))
import paired
from train_sft import configure_cuda, load_adapter, new_model, save_adapter

paired.SYSTEM = (
    "Play Slay the Spire 2 as the Defect at Ascension 10. Seek a full clear. Use the visible facts and rules. "
    "Situation states the main constraint without naming a winner. Compare two legal moves. "
    "Payoff checks target and block-adjusted lethal, survival with the whole feasible turn, remaining energy "
    "and playable follow-ups, draw uncertainty and bad draws, and both helpful and harmful interactions. "
    "Mention only relevant mechanisms. Treat unknown draws as conditional. For macro choices, connect the tradeoff "
    "to deck cycling and future attack, block, energy or draw. Action chooses exactly one legal label. "
    "Return four lines in order: "
)
paired.LIMIT = 320
MODE = "reason_first"
BATCH = 32
MICRO = 2
SEED = 821731
SOURCE = EFFECTS / "train/adapter.pt"
EXPECTED = "91de9e297cbd8dcc1e82bf8e55f36ba10eaccd32ecaeca77e59cc08f66ea17af"


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


class EnemyRules:
    def __init__(self):
        loc = rollout.PREVIOUS / "game/res/localization/eng"
        powers = json.loads((loc/"powers.json").read_text(encoding="utf-8-sig"))
        self.powers = {name:key.removesuffix(".title") for key,name in powers.items() if key.endswith(".title")}
        self.text = powers
        cards = json.loads((loc/"cards.json").read_text(encoding="utf-8-sig"))
        catalog = json.loads((rollout.ENGINE/"engine/catalog/v0.111.0/catalog.json").read_text())
        self.types = {cards[key+".title"]:entry["type"] for entry in catalog["entities"]
                      if entry["key"].startswith("CARD.") and entry.get("type")
                      and (key:=entry["key"].split(".",1)[1])+".title" in cards}

    def add(self, row):
        if row["phase"] != "combat":
            return row
        state, marker, rest = row["prompt"].partition("\n\nRelevant rules and card effects:\n")
        if not marker:
            return row
        rules = {}
        for line in state.splitlines():
            if not line.startswith("Enemy ") or "intent defeated;" in line:
                continue
            for token in line.split("; powers ")[-1].split(", "):
                match = re.fullmatch(r"(.+) (-?\d+)",token)
                if not match or match[1] not in self.powers:
                    continue
                key = self.powers[match[1]]
                smart = self.text.get(key+".smartDescription","").replace("{Amount}",match[2])
                fallback = self.text.get(key+".description","")
                if not smart or re.search(r"[{}]",smart):
                    smart = fallback if not re.search(r"\d|[{}]",fallback) else ""
                if smart:
                    rules[match[1]] = rule_text(smart)
        if not rules:
            return row
        context = [f"{name}: {effect}" for name,effect in rules.items()]
        if any("Tainted" in x for x in context):
            context.append("Playing a Tainted card applies its Tainted amount to the player. "
                           "That increases damage taken per incoming attack hit this turn.")
            hand = next((x[6:] for x in state.splitlines() if x.startswith("Hand: ")), "")
            types = dict.fromkeys((name,self.types[name]) for card in hand.split("; ")
                                  if (name:=re.sub(r"\s*\+\d+$","",card.split(" (cost",1)[0])) in self.types)
            if types:
                context.append("Visible card types: " + ", ".join(f"{name} ({kind})" for name,kind in types))
        return {**row,"prompt":state+marker+"\n".join(context)+"\n"+rest}


def diagnostic(tokenizer):
    replay_path = WORK.parent / "defect_qwen4b_a10_retry_20261201/engine_replays.json.gz"
    if not replay_path.is_file():
        return []
    import gzip
    labels = list(rollout.label_tokens(tokenizer, rollout.action_labels(tokenizer)))
    targets = {"Q4V0009":(133,138,139,144,145),"Q4V0011":(327,330,331,332,337,338)}
    cases = []
    with gzip.open(replay_path,"rt",encoding="utf-8") as source:
        replays = json.load(source)
    from effect_data import EffectRenderer
    game = rollout.game_setup()
    with rollout.env.VecEnv(1, labels=True) as engine:
        renderer = EffectRenderer(rollout.make_renderer(engine, game), game)
        for replay in replays:
            seed = replay["seed"]
            for step in targets.get(seed,()):
                row = replay["rows"][step]
                rendered = renderer.render(row["before"])
                legal = labels[:row["n"]]
                cases.append({"id":f"{seed}:{step}","seed":seed,"phase":"combat","family":"fatal_battle",
                              "prompt":rollout.render_prompt(rendered,legal,[],""),"historical_action":legal[row["action"]]})
    return cases


@torch.inference_mode()
@torch.autocast("cuda", dtype=torch.bfloat16)
def evaluate(model, tok, records, destination, name):
    model.eval()
    archive = []
    metrics = {}
    for start in range(0,len(records),8):
        batch = records[start:start+8]
        if not batch:
            continue
        inputs = tok([paired.chat(tok,row,MODE) for row in batch],padding=True,add_special_tokens=False,
                     return_tensors="pt").to("cuda")
        answers = model.generate(**inputs,do_sample=False,max_new_tokens=paired.LIMIT,use_cache=True,
                                 pad_token_id=tok.pad_token_id,temperature=None,top_p=None,top_k=None)
        bodies = tok.batch_decode(answers[:,inputs.input_ids.shape[1]:],skip_special_tokens=True)
        for row, text in zip(batch,bodies):
            moves = paired.parts(row["prompt"])[2]
            action, form = paired.inspect_response(text,moves,MODE)
            result = {**row,"text":text,"action":action,"format_complete":form,
                      "chosen_move":moves.get(action)}
            if "historical_action" in row:
                result["historical_move"] = moves[row["historical_action"]]
            else:
                exact = action == row["gold"]
                equivalent = action in row["equivalent"]
                for group in ("overall", row["phase"], row["family"]):
                    metrics.setdefault(group,Counter()).update(n=1,valid=int(action is not None),
                                                               exact=int(exact),equivalent=int(equivalent),format=int(form))
                result.update(exact=exact,equivalent_match=equivalent)
            archive.append(result)
    paired.dump(destination / f"{name}_generations.json",archive)
    return metrics


def ordered(data):
    rng = random.Random(SEED)
    rng.shuffle(data)
    for i in range(0,len(data),12*BATCH):
        block = sorted(data[i:i+12*BATCH],key=lambda x:len(x[0]))
        batches = [block[j:j+BATCH] for j in range(0,len(block),BATCH)]
        rng.shuffle(batches)
        yield from batches


def fit(args):
    started = time.monotonic()
    configure_cuda()
    torch.manual_seed(SEED)
    data = WORK / ("smoke" if args.smoke else "data")
    destination = WORK / ("smoke_fit" if args.smoke else "run")
    destination.mkdir(exist_ok=True)
    tok = paired.tokenizer()
    enemy_rules = EnemyRules()
    training = []
    skipped = []
    for row in rows(data/"train.jsonl.gz"):
        try:
            training.append(paired.encode(tok,enemy_rules.add(row),MODE))
        except ValueError as error:
            if "Budget exceeded" not in str(error):
                raise
            skipped.append(row["id"])
    capacity = json.loads((data/"manifest.json").read_text())["train"]
    if len(training) < (64 if args.smoke else capacity*0.98):
        raise ValueError(f"Too many filtered rows: {len(training)}/{capacity}")
    if digest(SOURCE) != EXPECTED:
        raise ValueError("Unexpected source weights")
    model = load_adapter(new_model(),SOURCE,training=True,rank=args.rank)
    checked = [enemy_rules.add(row) for row in rows(data/"dev.jsonl.gz")]
    probe = [] if args.smoke else [enemy_rules.add(row) for row in diagnostic(tok)]
    # The early check is small so the first update starts promptly.
    baseline_set = checked[:8] if args.smoke else checked
    model.gradient_checkpointing_disable()
    before = evaluate(model,tok,baseline_set,destination,"before")
    if probe:
        evaluate(model,tok,probe,destination,"historical_before")
    print(json.dumps({"train":len(training),"skipped":len(skipped),"before":before,"seconds":round(time.monotonic()-started)}),flush=True)
    model.train()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant":False})
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params,lr=2e-5,fused=True)
    history = []
    seen = 0
    for batch in ordered(training):
        n_other = sum(len(seq)-context-1 for seq,context,_ in batch)
        optimizer.zero_grad(set_to_none=True)
        totals = torch.zeros(2,device="cuda")
        for j in range(0,len(batch),MICRO):
            with torch.autocast("cuda",dtype=torch.bfloat16):
                actions, explanation = paired.losses(model,batch[j:j+MICRO],tok.pad_token_id)
                loss = actions/len(batch) + 0.4*explanation/n_other
            loss.backward()
            totals += torch.stack((actions.detach()/len(batch),explanation.detach()/n_other))
        torch.nn.utils.clip_grad_norm_(params,1.0,error_if_nonfinite=True)
        optimizer.step()
        seen += len(batch)
        if seen % 256 == 0 or seen == len(training) or args.smoke:
            a,r = totals.cpu().tolist()
            state = {"seen":seen,"action_loss":a,"explanation_loss":r,"seconds":round(time.monotonic()-started,1)}
            history.append(state)
            print(json.dumps(state),flush=True)
        if seen in (2048,8192) or seen == len(training):
            save_adapter(model,args,destination/f"adapter_{seen}.pt")
    model.gradient_checkpointing_disable()
    after = evaluate(model,tok,baseline_set,destination,"after")
    if probe:
        evaluate(model,tok,probe,destination,"historical_after")
    paired.dump(destination/"summary.json", {"train":seen,"train_skipped":skipped,"adapter_source_sha256":EXPECTED,
                 "before":before,"after":after,"history":history,"seconds":round(time.monotonic()-started,1)})
    print(json.dumps({"seen":seen,"after":after}),flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke",action="store_true")
    args = parser.parse_args()
    args.rank = 8
    fit(args)
