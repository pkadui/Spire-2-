"""Add engine states and localized action metadata to the captured matches."""

import gzip
import json
from pathlib import Path

import numpy as np

from replay import HERE, SEEDS, EffectRenderer, rollout


def export(seed, game):
    result = json.loads((HERE / "output" / f"{seed}.json").read_text(encoding="utf-8"))
    rows = []
    with rollout.env.VecEnv(1, labels=True) as engine:
        renderer = EffectRenderer(rollout.make_renderer(engine, game), game)
        obs = engine.reset_some({0: rollout.reset_spec(seed)})[0]
        for step, action in enumerate(result["actions"]):
            if obs.done or obs.stuck or not 0 <= action < obs.num_actions:
                raise ValueError(f"{seed} replay diverged at step {step}")
            raw = rollout.describe(obs, 0, np.zeros(obs.num_actions))
            view = renderer.render(raw)
            nxt = engine.step([action])[0]
            rows.append({"step": step, "action": action, "n": obs.num_actions, "before": raw,
                         "after": {"floor": nxt.floor, "hp": nxt.hp, "battles_won": nxt.combats_won,
                                   "done": nxt.done}, "battles_won_before": obs.combats_won,
                         "candidates_en": view["actions"]})
            obs = nxt
        terminal = rollout.terminal(obs, False)
        if any(result[k] != v for k, v in terminal.items()) or obs.combats_won != result["battles_won"]:
            raise ValueError(f"{seed} terminal mismatch: {terminal}")
    out = HERE / "output" / f"{seed}_states.json.gz"
    temp = out.with_suffix(".tmp")
    with gzip.open(temp, "wt", encoding="utf-8") as handle:
        json.dump({"vocab": renderer.vocab, "rows": rows}, handle, ensure_ascii=False, separators=(",", ":"))
    temp.replace(out)
    print(seed, len(rows), terminal, flush=True)


if __name__ == "__main__":
    game = rollout.game_setup()
    for seed in SEEDS:
        export(seed, game)
