"""Run a SkyDiscover-style evaluator (evaluate.py + wrapper.py) in an isolated venv."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Dict, Optional

from openevolve.modular_utils.venv_eval_runner import run_evaluator_in_venv


def evaluate_via_venv_bundle(
    program_path: str,
    *,
    task_name: str,
    evaluator_dir: Path,
    timeout_s: int = 420,
    repo_root_parents_up: int = 3,
) -> Dict[str, Any]:
    """
    evaluator_dir must contain requirements.txt and evaluator.py (wrapper on __main__).
    Task venv: ``${SAVE_CACHE_ROOT:-<repo>/save}/task_venvs/<task_name>``.
    """
    d = Path(evaluator_dir).resolve()
    requirements = d / "requirements.txt"
    evaluator_py = d / "evaluator.py"
    if not requirements.exists() or not evaluator_py.exists():
        raise FileNotFoundError(f"Missing requirements.txt or evaluator.py under {d}")

    repo_root = Path(__file__).resolve().parents[repo_root_parents_up]
    cache_root = Path(os.environ.get("SAVE_CACHE_ROOT", str(repo_root / "save"))).resolve()
    venv_dir = cache_root / "task_venvs" / task_name

    rc, out, err = run_evaluator_in_venv(
        venv_dir=str(venv_dir),
        requirements_txt=str(requirements),
        evaluator_py=str(evaluator_py),
        program_path=program_path,
        timeout_s=timeout_s,
    )
    try:
        obj = json.loads((out or "").strip() or "{}")
    except Exception:
        obj = {
            "status": "error",
            "combined_score": 0.0,
            "metrics": {"combined_score": 0.0},
            "artifacts": {},
        }
        obj["artifacts"]["raw_stdout"] = (out or "")[-8000:]
        obj["artifacts"]["raw_stderr"] = (err or "")[-8000:]
        obj["artifacts"]["returncode"] = str(rc)

    metrics = obj.get("metrics") if isinstance(obj, dict) else None
    if not isinstance(metrics, dict):
        metrics = {}
    if "combined_score" not in metrics:
        metrics["combined_score"] = float(obj.get("combined_score", 0.0) or 0.0)

    # wrapper puts string reasons in artifacts only; expose for CLI/debug (OpenEvolve 通常只用数值 fields)
    arts = obj.get("artifacts") if isinstance(obj, dict) else None
    if isinstance(arts, dict):
        err = arts.get("error")
        if isinstance(err, str) and err.strip():
            metrics["eval_error"] = err.strip()
    return metrics
