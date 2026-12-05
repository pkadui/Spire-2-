"""Evaluate frozen Defect policies on complete Ironclad runs."""

from collections import Counter
import json
import os
from pathlib import Path
import sys

import numpy as np

WORK = Path(__file__).resolve().parent
ROOT = WORK.parent
sys.path.insert(0, str(ROOT / "defect_clear_20261128"))
import clear_runs

CHARACTER = "IRONCLAD"
EXPERIMENTS = {
    "stage3": ROOT / "defect_distill_scale_20261129/runs/stage3/best.pt",
    "control": ROOT / "defect_opd_formal_20261129/round4/control-fit/best.pt",
    "opd": ROOT / "defect_opd_formal_20261129/round4/opd-fit/best.pt",
}
BaseRenderer = clear_runs.Renderer
original_reset = clear_runs.reset_spec
original_write = clear_runs.write_json


class IroncladRenderer(BaseRenderer):
    def render(self, row):
        rendered = super().render(row)
        lines = rendered["state"].split("\n", 2)
        if not lines[1].startswith("Defect "):
            raise ValueError("Expected the established character header")
        lines[1] = "Ironclad " + lines[1].removeprefix("Defect ")
        return {**rendered, "state": "\n".join(lines)}


def reset_ironclad(seed):
    return {**original_reset(seed), "character": CHARACTER}


def tagged_output(path, value):
    if "summary" in value:
        value["summary"]["character"] = CHARACTER
        value["summary"]["renderer"] = "unchanged_except_role_header"
    else:
        value["character"] = CHARACTER
    original_write(path, value)


def check_opening():
    os.environ["STS2_GAME_DIR"] = str(WORK / "game")
    clear_runs.env.DOTNET = ROOT / "dotnet/dotnet"
    with clear_runs.env.Sts2Env(labels=True) as engine:
        keys = engine.vocab()
        obs = engine.reset_run(CHARACTER, 10, "ICSM0000")
        row = clear_runs.describe(obs, 0, np.zeros(obs.num_actions, dtype=np.float32))
    deck = Counter(keys[key] for key, _ in row["deck"])
    if deck.get("CARD.BASH") != 1 or "CARD.STRIKE_IRONCLAD" not in deck or "CARD.ZAP" in deck:
        raise RuntimeError(f"Unexpected Ironclad starter deck: {deck}")
    return {"character": CHARACTER, "ascension": 10, "deck": dict(deck)}


def summarize(count):
    expected = {f"ICZ{i:04d}" for i in range(count)}
    arms, records = {}, {}
    for arm, checkpoint in EXPERIMENTS.items():
        doc = json.loads((WORK / "online" / f"{arm}.json").read_text(encoding="utf-8"))
        s = doc["summary"]
        rows = doc["runs"]
        if (len(rows) != count or {r["seed"] for r in rows} != expected
                or s["character"] != CHARACTER or s["game_version"] != "v0.111.1" or s["ascension"] != 10
                or not s["student_only"] or Path(s["checkpoint"]).resolve() != checkpoint.resolve()):
            raise ValueError(f"Unexpected evaluation protocol for {arm}")
        records[arm] = {row["seed"]: row for row in rows}
        arms[arm] = {**s, "clear_rate": s["wins"] / count, "max_floor": max(r["floor"] for r in rows),
                     "reached_floor_30": sum(r["floor"] >= 30 for r in rows),
                     "terminations": dict(Counter(r["termination"] for r in rows))}
    paired = {}
    for arm in ("stage3", "control"):
        diff = np.array([int(records["opd"][s]["win"]) - int(records[arm][s]["win"]) for s in sorted(expected)])
        bootstrap = np.random.default_rng(53105).choice(diff, (5000, count), replace=True).mean(axis=1)
        paired[f"opd_vs_{arm}"] = {"win_rate_delta": float(diff.mean()),
                                  "paired_bootstrap_ci95": np.quantile(bootstrap, (0.025, 0.975)).tolist(),
                                  "new_wins": int((diff == 1).sum()), "lost_wins": int((diff == -1).sum())}
    original_write(WORK / "report.json", {"character": CHARACTER, "arms": arms, "paired": paired})


if __name__ == "__main__":
    if sys.argv[1:] == ["--check-opening"]:
        original_write(WORK / "opening.json", check_opening())
    elif len(sys.argv) == 3 and sys.argv[1] == "--summarize":
        summarize(int(sys.argv[2]))
    else:
        clear_runs.EXPERIMENT = WORK
        clear_runs.Renderer = IroncladRenderer
        clear_runs.reset_spec = reset_ironclad
        clear_runs.write_json = tagged_output
        clear_runs.main()
