import json
import os
import sys
from pathlib import Path

from openevolve.modular_utils.skydiscover_task_eval import evaluate_via_venv_bundle


def evaluate(program_path, temp_dir=None):
    return evaluate_via_venv_bundle(
        program_path,
        task_name="llm_sql",
        evaluator_dir=Path(__file__).resolve().parent / "task_evaluator",
        # Default matches Sky ADRS llm_sql evaluator.timeout (360s); override with LLM_SQL_EVAL_TIMEOUT_S.
        timeout_s=int(os.environ.get("LLM_SQL_EVAL_TIMEOUT_S", "360")),
    )


if __name__ == "__main__":
    if len(sys.argv) > 1:
        print(json.dumps(evaluate(sys.argv[1]), ensure_ascii=False, indent=2))
    else:
        print("Usage: python evaluator_modular.py <program_path>")
