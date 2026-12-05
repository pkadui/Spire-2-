"""Remove fixed orb boilerplate where the visible decision does not use it."""
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path
import re

WORK = Path(__file__).resolve().parent
SOURCE = WORK.parent / "defect_qwen4b_tactical_reason_20261201" / "data"
RULES = "\n\nRelevant rules and card effects:\n"
LEGAL = "\n\nLegal moves:\n"
BASE = (
    "Channel creates an orb. With all slots occupied, it evokes the oldest orb. "
    "Evoke triggers an orb's active effect. Focus increases orb effectiveness, "
    "except Plasma. Frost gains Block; Lightning damages a random enemy. "
    "Card effects use the displayed in-fight numbers when available."
)
CHANNEL = (
    "Attack, block, energy, draw. Channel fills an empty slot without evoking. "
    "When full, channel evokes the oldest orb before adding the new one."
)
PASSIVES = (
    "Lightning passive: random enemy damage at end of turn. Lightning evoke: random enemy damage now. "
    "Frost passive: end-of-turn block. Frost evoke: block now."
)
FROST_RULE = "Frost passive: end-of-turn block. Frost evoke: block now."
LIGHTNING_RULE = "Lightning passive: random enemy damage at end of turn. Lightning evoke: random enemy damage now."
CHANNEL_RULE = "Channel fills an empty slot without evoking. When full, channel evokes the oldest orb first."
FOCUS_RULE = "Focus increases orb effectiveness, except Plasma."
ZERO = re.compile(r"^End turn forecast: Frost block 0(?:\.0+)?, HP loss ", re.M)
POSITIVE = re.compile(r"^End turn forecast: Frost block (?!0(?:\.0+)?,)\d+(?:\.\d+)?, HP loss ", re.M)
ORB_WORDS = re.compile(r"\b(?:channel|evok(?:e|es|ed|ing)|focus|orb(?:s)?|frost|lightning|plasma)\b", re.I)
NAMED_MOVE = re.compile(
    r"^(?:play|use potion|discard potion|buy|take card reward|select)\s+"
    r"(.+?)(?:\s+target:|\s+price\s+\d+|\s+\|\s+Outcome:|$)", re.I
)


def read_rows(path):
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        yield from map(json.loads, handle)


def write_rows(path, rows):
    temp = path.with_suffix(".tmp")
    with gzip.open(temp, "wt", encoding="utf-8", compresslevel=4) as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    temp.replace(path)


def normalized_name(text):
    return " ".join(text.casefold().split()).replace(" +", "+")


def legal_mechanics(moves, effect_lines):
    by_name = {}
    for line in effect_lines:
        title, colon, effect = line.partition(": ")
        if colon:
            title = normalized_name(re.sub(r"\s*\[[^]]+\]$", "", title))
            by_name[title] = effect
    visible = []
    for line in moves.splitlines():
        _, sep, move = line.partition(": ")
        if not sep:
            continue
        visible.append(move)
        if match := NAMED_MOVE.match(move):
            name = normalized_name(match[1])
            bare = re.sub(r"\+\d+$", "", name)
            if detail := by_name.get(name, by_name.get(bare)):
                visible.append(detail)
        if " target: " in move:
            target = normalized_name(move.split(" target: ", 1)[1])
            if detail := by_name.get(target):
                visible.append(detail)
    return "\n".join(visible)


def clean_prompt(prompt, phase):
    head, separator, legal = prompt.rpartition(LEGAL)
    if not separator:
        raise ValueError("Missing legal candidates")
    state, marker, mechanics = head.partition(RULES)
    card_rules = [line for line in mechanics.splitlines() if line != BASE]
    before = state.splitlines()
    orb_state = next((line for line in before if line.startswith("Orbs ")), "")
    candidate = legal_mechanics(legal, card_rules)
    frost = bool(POSITIVE.search(state) or re.search(r"\bFrost\s*\(", orb_state)
                 or re.search(r"\bfrost\b", candidate, re.I))
    lightning = bool(re.search(r"\bLightning\s*\(", orb_state)
                     or re.search(r"\blightning\b", candidate, re.I))
    channel = bool(ORB_WORDS.search(candidate) or "New orb defaults before modifiers:" in state)
    focus = bool(re.search(r"\bfocus\b", candidate, re.I)
                 or any(line.startswith("Powers: ") and re.search(r"\bFocus\b", line) for line in before))
    counts = Counter()
    lines = []
    for line in before:
        if ZERO.match(line):
            line = ZERO.sub("End turn forecast: HP loss ", line)
            counts["zero_frost_field_removed"] += 1
        elif line == CHANNEL:
            counts["standing_channel_explainer_replaced"] += 1
            if channel:
                lines.append(CHANNEL_RULE)
            continue
        elif line == PASSIVES:
            if lightning:
                lines.append(LIGHTNING_RULE)
            if frost:
                lines.append(FROST_RULE)
            counts["standing_frost_explainer_removed"] += not frost
            counts["standing_lightning_explainer_removed"] += not lightning
            continue
        elif line.startswith("The next channel evokes oldest ") and not channel:
            counts["unused_next_channel_hint_removed"] += 1
            continue
        lines.append(line)
    if focus and BASE in mechanics:
        card_rules.insert(0, FOCUS_RULE)
    if phase == "macro" and channel and BASE in mechanics:
        card_rules.insert(0, CHANNEL_RULE)
    counts["unconditional_rule_paragraph_removed"] += BASE in mechanics
    rendered = "\n".join(lines) + (marker + "\n".join(card_rules) if marker else "")
    updated = rendered + separator + legal
    assert updated.split(LEGAL,1)[1] == legal
    if POSITIVE.search(state):
        assert POSITIVE.search(updated).group() == POSITIVE.search(state).group()
    return updated, counts


def main():
    output = WORK / "cleaned"
    output.mkdir(exist_ok=True)
    summary = {}
    for split in ("train","dev"):
        path = SOURCE / f"{split}.jsonl.gz"
        totals = Counter()
        selected = []
        for row in read_rows(path):
            prompt, audit = clean_prompt(row["prompt"],row["phase"])
            totals.update(audit)
            totals["rows"] += 1
            totals["changed"] += prompt != row["prompt"]
            selected.append({**row,"prompt":prompt})
        write_rows(output / path.name, selected)
        summary[split] = {"source":str(path.relative_to(WORK.parent)),
                          "source_sha256":hashlib.sha256(path.read_bytes()).hexdigest(),
                          "changes":dict(totals)}
    target=output/"manifest.json"
    target.write_text(json.dumps(summary,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
