import json
import sys
from pathlib import Path

from openevolve.modular_utils.skydiscover_task_eval import evaluate_via_venv_bundle


def evaluate(program_path, temp_dir=None):
    return evaluate_via_venv_bundle(
        program_path,
        task_name="minmax_distance_3d14",
        evaluator_dir=Path(__file__).resolve().parent / "task_evaluator",
        timeout_s=360,
    )


if __name__ == "__main__":
    if len(sys.argv) > 1:
        print(json.dumps(evaluate(sys.argv[1]), ensure_ascii=False, indent=2))
    else:
        print("Usage: python evaluator_modular.py <program_path>")

