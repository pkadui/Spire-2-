"""Use the established student-only evaluator with the isolated PPO game copy."""

from pathlib import Path
import sys

WORK = Path(__file__).resolve().parent
sys.path.insert(0, str(WORK.parent / "defect_clear_20261128"))
import clear_runs

clear_runs.EXPERIMENT = WORK

if __name__ == "__main__":
    clear_runs.main()
