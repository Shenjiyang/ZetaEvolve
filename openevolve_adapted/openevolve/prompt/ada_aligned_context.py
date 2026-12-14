"""
Optional AdaEvolve-aligned prompt context for fair API comparisons.

When enabled (default ``prompt.align_ada_context: true``, or env
``ALIGN_ADA_CONTEXT=1``), evolution prompts additionally include:
  1. Full task ``evaluator.py`` source (how scores are computed)
  2. AdaEvolve's Technique Guidance menu (scipy/numpy/etc.)

Set ``align_ada_context: false`` or ``ALIGN_ADA_CONTEXT=0`` to omit both additions.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Optional, Tuple


def align_ada_context_enabled(prompt_config: Any) -> bool:
    """Resolve switch: env ALIGN_ADA_CONTEXT overrides yaml when set."""
    env = (os.environ.get("ALIGN_ADA_CONTEXT") or "").strip().lower()
    if env in ("1", "true", "yes", "on"):
        return True
    if env in ("0", "false", "no", "off"):
        return False
    return bool(getattr(prompt_config, "align_ada_context", False))


def resolve_task_evaluator_py(evaluation_file: Optional[str]) -> Optional[Path]:
    """
    Map modular evaluator path → task_evaluator/evaluator.py when present.
    """
    if not evaluation_file:
        return None
    p = Path(evaluation_file).resolve()
    bundled = p.parent / "task_evaluator" / "evaluator.py"
    if bundled.is_file():
        return bundled
    if p.is_file() and p.name == "evaluator.py":
        return p
    return None


def load_evaluator_source(evaluator_py: Optional[Path]) -> str:
    if evaluator_py is None or not evaluator_py.is_file():
        return ""
    try:
        return evaluator_py.read_text(encoding="utf-8")
    except Exception:
        return ""


def ada_technique_guidance(*, eval_timeout: int = 360) -> str:
    """Strong library-first Technique Guidance for fair Ada-aligned comparisons."""
    return f"""## Technique Guidance (MANDATORY — library-first)

**Available libraries (already installed):** `scipy`, `numpy`, `scikit-learn`. Optionally `networkx` / `pandas` when the task needs them. PyTorch and TensorFlow are NOT available. Do NOT `pip install` anything.

### HARD REQUIREMENT — use advanced libraries
You MUST improve the solution by calling **scipy / sklearn** (or networkx when graph-structured), not by polishing a numpy-only greedy heuristic.

- **Prefer / default to these APIs:**
  - `scipy.optimize.linprog` (LP relaxation + rounding for assignment / packing / placement)
  - `scipy.optimize.linear_sum_assignment` (Hungarian / bipartite matching)
  - `scipy.optimize.minimize` with SLSQP / trust-constr for continuous relaxations
  - `sklearn.cluster.KMeans` / spectral-style clustering for grouping before assignment
  - `scipy.sparse` / `scipy.linalg` when the structure is linear-algebraic
- **Every improved program SHOULD contain** an `import` from `scipy` or `sklearn` (e.g. `from scipy.optimize import linprog`) and actually use that call on the hot path.
- Numpy is only for array plumbing (shapes, masks, argsort). **Numpy-only greedy / BFD / random-shuffle local search is NOT an acceptable main strategy.**

### Problem-type menu (pick a library path, not a hand-rolled loop)
**Continuous + constraints:** `scipy.optimize.minimize` (SLSQP, trust-constr); multi-start initials OK.  
**Discrete / combinatorial / placement / bin-packing:** `linprog` or `linear_sum_assignment` (+ rounding / repair). Clustering via `sklearn` then assign is OK.  
**Graph / network:** NetworkX (shortest path, MST, flow) or spectral ordering via scipy/sklearn.  
**Filtering / denoising:** `scipy.signal` directly (`medfilt`, `savgol_filter`, `wiener`) — do NOT wrap filters in outer `minimize` hyperparameter search.

### ANTI-PATTERNS (do NOT do these)
1. **Do NOT** ship another pure-numpy greedy / look-ahead / random-permutation search as the “improvement”.
2. **Do NOT** use multi-stage optimize-then-optimize pipelines; one library solve (+ light deterministic rounding/repair) is preferred.
3. **Do NOT** use `scipy.optimize.minimize` only to tune hyperparameters of another heuristic.
4. **Do NOT** add DEAP / GA frameworks / extra pip packages.

Be concrete: name the exact `library.function` you add, wire it into `compute_*` / the evolve block, and keep the eval under ~{int(eval_timeout)}s.
"""


def build_ada_aligned_system_block(
    *,
    task_message: str,
    evaluator_source: str,
    eval_timeout: int = 360,
) -> str:
    """Compose Ada-style system/context block."""
    parts = ["# Task Description", ""]
    if evaluator_source.strip():
        parts.append(evaluator_source.rstrip())
        parts.append("")
    if task_message.strip():
        parts.append(task_message.strip())
        parts.append("")
    parts.append(ada_technique_guidance(eval_timeout=eval_timeout).rstrip())
    parts.append("")
    return "\n".join(parts)


def maybe_augment_messages(
    system_message: str,
    user_message: str,
    prompt_config: Any,
    *,
    task_message: str = "",
    eval_timeout: int = 360,
) -> Tuple[str, str]:
    """
    If align_ada_context is enabled, replace/augment the system message with
    evaluator source + task description + Technique Guidance.
    """
    if not align_ada_context_enabled(prompt_config):
        return system_message, user_message

    path_str = getattr(prompt_config, "evaluator_code_path", None)
    evaluator_py = Path(path_str).resolve() if path_str else None
    if evaluator_py is not None and not evaluator_py.is_file():
        evaluator_py = None
    evaluator_source = load_evaluator_source(evaluator_py)

    base_task = (task_message or "").strip()
    if not base_task:
        # Fall back to whatever was already used as the short task brief.
        base_task = (system_message or "").strip()

    aligned = build_ada_aligned_system_block(
        task_message=base_task,
        evaluator_source=evaluator_source,
        eval_timeout=eval_timeout,
    )
    return aligned, user_message
