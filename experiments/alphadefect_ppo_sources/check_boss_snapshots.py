"""Check whether the public AlphaDefect boss snapshots load in the experiment engine."""

import argparse
import json
import os
from pathlib import Path
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    source = Path(__file__).resolve().parent
    experiment = source.parent
    game_dir = source / "game"
    release = json.loads((game_dir / "release_info.json").read_text(encoding="utf-8"))
    os.environ["STS2_GAME_DIR"] = str(game_dir)
    os.environ["DOTNET_CLI_HOME"] = str(source / "cache/dotnet")
    os.environ["DOTNET_CLI_TELEMETRY_OPTOUT"] = "1"
    sys.path.insert(0, str(experiment / "game-v0.111.0/python"))
    from sts2env import EngineError, Sts2Env, env

    env.DOTNET = experiment / "dotnet/dotnet"
    document = json.loads((source / "boss3_exam.json").read_text(encoding="utf-8"))
    cases = []
    with Sts2Env() as engine:
        for item in document["items"]:
            record = {"id": item["id"], "encounter": item["encounter"], "next_encounter": item["next_encounter"]}
            try:
                frame = engine.reset_combat(item["spec"])
                record.update(ok=frame.in_combat and not frame.done and frame.num_actions > 0,
                              actions=frame.num_actions, hp=frame.hp, max_hp=frame.max_hp)
            except EngineError as ex:
                record.update(ok=False, error=str(ex).splitlines()[0])
            cases.append(record)
    result = {"game_version": release["version"], "source_cases": len(cases),
              "restored_to_legal_combat_decision": sum(case["ok"] for case in cases), "cases": cases}
    with args.output.open("x", encoding="utf-8") as handle:
        json.dump(result, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    print(json.dumps({k: v for k, v in result.items() if k != "cases"}))
    if result["restored_to_legal_combat_decision"] != len(cases):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
