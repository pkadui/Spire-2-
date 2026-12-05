"""Use the existing student-only evaluator with this experiment's game copy."""

from pathlib import Path
import sys

EXPERIMENT = Path(__file__).resolve().parent
sys.path.insert(0, str(EXPERIMENT.parent / "defect_clear_20261128"))
import clear_runs

clear_runs.EXPERIMENT = EXPERIMENT

if __name__ == "__main__":
    clear_runs.main()
