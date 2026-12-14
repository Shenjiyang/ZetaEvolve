"""
Frontier scoring primitives (parent selection / diagnostics).

Stateless score computation over FrontierNode views; used by the evolving gym.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Optional, Sequence

@dataclass
class FrontierNode:
    """Per-program view for frontier score: value, visits, Δmax, stagnation."""

    id: str
    parent_id: Optional[str]
    value: float  # V(s)

    visit_count: int = 0  # n_s
    delta_max: float = 0.0  # Δmax(s)
    stagnation_rounds: int = 0  # t_s


def compute_zetaevolve_scores(
    nodes: Dict[str, FrontierNode],
    candidate_ids: Sequence[str],
    alpha: float,
    beta: float,
    rho_s: float,
    rho_delta: float,
    k: float,
    T: float,
    decay_mode: str = "rho",
    use_stagnation_decay: bool = True,
    use_current_decay: bool = True,
    use_delta: bool = True,
) -> Dict[str, float]:
    """
    ZetaEvolve frontier (denominator D = ln(e + k T), natural log):
      V(h_o) = α s(o) ρ_s^((n_o + t_o) / D)
             + β Δ_max(o) ρ_Δ^(2 n_o / D)

    Ablation switches:
    - decay_mode="puct_reciprocal" replaces ρ^x with PUCT-style 1 / (1 + count)
    - use_stagnation_decay=False removes t_o from the current-score decay
    - use_current_decay=False removes all decay from the current-score term
    - use_delta=False removes the Δ_max child-improvement term

    - k (search_decay_k): multiplier on T inside D, e.g. k=0.1 ⇒ D = ln(e + 0.1 T)
    - n_o = max(0, n_raw - 1), t_o = max(0, t_raw - 1) with n_raw=visit_count, t_raw=stagnation_rounds
    - T should be global_rollout_index + 1 (step 0 → T=1)
    """
    if not candidate_ids:
        return {}

    # Clamp to (0, 1) for numerical safety if yaml is slightly out of range.
    rs = min(1.0 - 1e-12, max(1e-12, float(rho_s)))
    rd = min(1.0 - 1e-12, max(1e-12, float(rho_delta)))

    kk = float(k) if k and float(k) > 0 else 0.1
    Tp = max(1e-12, float(T))
    denom = math.log(math.e + kk * Tp)
    if denom <= 1e-15:
        denom = 1e-15

    scores: Dict[str, float] = {}
    for nid in candidate_ids:
        node = nodes[nid]
        n_raw = max(0, int(node.visit_count))
        n_o = n_raw - 1
        if n_o < 0:
            n_o = 0
        t_raw = max(0, int(node.stagnation_rounds))
        t_o = t_raw - 1
        if t_o < 0:
            t_o = 0

        current_decay_count = float(n_o)
        if use_stagnation_decay:
            current_decay_count += float(t_o)
        delta_decay_count = 2.0 * float(n_o)

        mode = str(decay_mode or "rho").strip().lower()
        if not use_current_decay:
            decay_s = 1.0
        elif mode in ("puct", "puct_reciprocal", "reciprocal", "one_over_n", "1/n"):
            decay_s = 1.0 / (1.0 + current_decay_count)
        else:
            decay_s = rs ** (current_decay_count / denom)

        if not use_delta:
            decay_d = 0.0
        elif mode in ("puct", "puct_reciprocal", "reciprocal", "one_over_n", "1/n"):
            decay_d = 1.0 / (1.0 + delta_decay_count)
        else:
            decay_d = rd ** (delta_decay_count / denom)

        term_v = float(alpha) * float(node.value) * decay_s
        term_d = float(beta) * float(node.delta_max) * decay_d
        scores[nid] = term_v + term_d

    return scores
