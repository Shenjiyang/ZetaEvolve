import json
import os
import sys
from pathlib import Path

from openevolve.modular_utils.venv_eval_runner import run_evaluator_in_venv


def evaluate(program_path, temp_dir=None):
    """
    Run Zeta docker_evaluator in a task venv. Scoring matches SkyDiscover signal_processing;
    optional process_signal entry point if run_signal_processing is absent.
    """
    eval_dir = Path(__file__).resolve().parent / "docker_evaluator"
    requirements = eval_dir / "requirements.txt"
    evaluator_py = eval_dir / "evaluator.py"

    # Store task venv under SAVE_CACHE_ROOT if present, else under repo save/.
    repo_root = Path(__file__).resolve().parents[4]
    cache_root = Path(os.environ.get("SAVE_CACHE_ROOT", str(repo_root / "save"))).resolve()
    venv_dir = cache_root / "task_venvs" / "signal_processing"

    rc, out, err = run_evaluator_in_venv(
        venv_dir=str(venv_dir),
        requirements_txt=str(requirements),
        evaluator_py=str(evaluator_py),
        program_path=program_path,
        timeout_s=360,
    )
    # evaluator.py prints a single JSON line to stdout (wrapper protocol)
    try:
        obj = json.loads((out or "").strip() or "{}")
    except Exception:
        obj = {"status": "error", "combined_score": 0.0, "metrics": {"combined_score": 0.0}, "artifacts": {}}
        obj["artifacts"]["raw_stdout"] = (out or "")[-8000:]
        obj["artifacts"]["raw_stderr"] = (err or "")[-8000:]
        obj["artifacts"]["returncode"] = str(rc)

    metrics = obj.get("metrics") if isinstance(obj, dict) else None
    if not isinstance(metrics, dict):
        metrics = {}
    if "combined_score" not in metrics:
        metrics["combined_score"] = float(obj.get("combined_score", 0.0) or 0.0)
    return metrics


if __name__ == "__main__":
    if len(sys.argv) > 1:
        m = evaluate(sys.argv[1])
        print(json.dumps(m, ensure_ascii=False, indent=2))
    else:
        print("Usage: python evaluator_modular.py <program_path>")
