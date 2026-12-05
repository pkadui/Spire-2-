"""Export engine observations for two existing action sequences without model inference."""
import gzip
import json

import numpy as np

from evaluate import WORK, rollout, EffectRenderer

SEEDS = ("Q4V0011", "Q4V0009")


def export(seed, game):
    result = json.loads((WORK / "results" / f"{seed}.json").read_text(encoding="utf-8"))
    trace = result["actions"]
    with rollout.env.VecEnv(1, labels=True) as engine:
        renderer = EffectRenderer(rollout.make_renderer(engine, game), game)
        obs = engine.reset_some({0: rollout.reset_spec(seed)})[0]
        rows = []
        for number, action in enumerate(trace):
            if obs.done or obs.stuck or not 0 <= action < obs.num_actions:
                raise ValueError(f"{seed} diverged at action {number}")
            before = rollout.describe(obs, action, np.zeros(obs.num_actions))
            rendered = renderer.render(before)
            following = engine.step([action])[0]
            rows.append({"step": number, "action": action, "n": obs.num_actions, "before": before,
                         "after": {"floor": following.floor, "hp": following.hp,
                                   "battles_won": following.combats_won, "done": following.done},
                         "battles_won_before": obs.combats_won, "candidates_en": rendered["actions"]})
            obs = following
        terminal = rollout.terminal(obs, len(trace) >= 2000)
        if any(terminal[k] != result[k] for k in terminal) or obs.combats_won != result["battles_won"]:
            raise ValueError(f"{seed} terminal mismatch: {terminal}")
        return {"seed": seed, "version": "v0.111.1", "ascension": 10, "result": result,
                "vocab": renderer.vocab, "rows": rows}


def main():
    game = rollout.game_setup()
    path = WORK / "engine_replays.json.gz"
    with gzip.open(path.with_suffix(".tmp"), "wt", encoding="utf-8") as handle:
        json.dump([export(seed, game) for seed in SEEDS], handle, ensure_ascii=False, separators=(",", ":"))
    path.with_suffix(".tmp").replace(path)


if __name__ == "__main__":
    main()
