"""
Write condensed step summary to train_log_simple.txt for quick inspection.

Adapted from ThetaEvolve: runs in the rollout loop so the file is written even when
optional recorder steps are off or fail.

Behavior vs search_method (see _frontier_enabled):
- Non-frontier (default MAP-Elites): score summary (incl. Top-5 by score),
  island stats, mid-band analysis, improvement nodes with trajectories.
- Frontier: all of the above, plus [Frontier] blocks: Top-5 by V(s), preselected
  parent batch (frontier scores, visits, delta_max, stagnation), sampled vs batch mismatch,
  and [Frontier][DB_RANK_PRE] continuation (selection-time ranking up to 50).
"""

from __future__ import annotations

import numbers
import os
from typing import Any, Dict, List, Optional, Tuple


MIDBAND_LO, MIDBAND_HI = 1.0, 2.0
EXCELLENT_THRESHOLD = 2.5

# SCORE SUMMARY "Valid": only programs with combined_score strictly above this (real runs).
# Excludes standardized error band (-0.4 .. -0.1), timeouts (-0.2), and other penalties <= -0.0001.
SCORE_SUMMARY_VALID_MIN = -0.0001


def _is_num(x: Any) -> bool:
    """True for int/float/numpy scalars; False for bool, None, str, etc."""
    if isinstance(x, bool):
        return False
    return isinstance(x, numbers.Real)


def _combined_score_is_train_log_valid(sc: Any) -> bool:
    """True iff combined_score is numeric and above the error/penalty band (for SCORE SUMMARY only)."""
    if not _is_num(sc):
        return False
    return float(sc) > SCORE_SUMMARY_VALID_MIN


def _get_sample_score(sample: Any) -> Optional[float]:
    """Extract a numeric score from rollout sample."""
    if sample is None:
        return None
    r = getattr(sample, "reward", None)
    if r is not None:
        if _is_num(r):
            return float(r)
        if isinstance(r, dict):
            m0 = r.get("metrics")
            if isinstance(m0, dict) and _is_num(m0.get("combined_score")):
                return float(m0["combined_score"])
            v = r.get("reward", r.get("combined_score"))
            return float(v) if _is_num(v) else None
    m = (getattr(sample, "metadata", None) or {}).get("metrics", {})
    if isinstance(m, dict) and _is_num(m.get("combined_score")):
        return float(m["combined_score"])
    return None


def _get_trajectory(db, program_id: str) -> List[Tuple[str, float]]:
    """Return the path from the root as (short program ID, score) pairs."""
    path: List[Tuple[str, float]] = []
    pid = program_id
    guard = 0
    while pid and pid in db.programs and guard < 128:
        p = db.programs[pid]
        sc = p.metrics.get("combined_score", 0.0) if getattr(p, "metrics", None) else 0.0
        path.append((pid[:8], float(sc) if _is_num(sc) else 0.0))
        pid = getattr(p, "parent_id", None)
        guard += 1
    return list(reversed(path))


def _compute_midband_stats(gym, data: List[List[Any]]) -> List[str]:
    lines: List[str] = []
    db = gym.database
    if not getattr(db, "programs", None):
        return lines

    midband_ids: List[str] = []
    for pid, p in db.programs.items():
        sc = (p.metrics or {}).get("combined_score") if getattr(p, "metrics", None) else None
        if _is_num(sc) and MIDBAND_LO <= float(sc) < MIDBAND_HI:
            midband_ids.append(pid)
    n_midband_in_db = len(midband_ids)

    sampled_parent_ids = set()
    midband_parent_stats: List[Tuple[float, List[float]]] = []

    for group in data:
        if not group:
            continue
        samples: List[Any] = []
        for item in group:
            if hasattr(item, "metadata") and (item.metadata or {}).get("parent_program"):
                samples.append(item)
            elif isinstance(item, (list, tuple)):
                samples.extend(
                    s for s in item if hasattr(s, "metadata") and (s.metadata or {}).get("parent_program")
                )
        if not samples:
            continue

        parent = samples[0].metadata.get("parent_program")
        if not parent or not hasattr(parent, "id"):
            continue
        parent_id = parent.id
        parent_score = float((parent.metrics or {}).get("combined_score", -1e9))
        if parent_score < -999:
            continue

        sampled_parent_ids.add(parent_id)
        child_scores = [s for s in (_get_sample_score(x) for x in samples) if s is not None]
        if MIDBAND_LO <= parent_score < MIDBAND_HI:
            midband_parent_stats.append((parent_score, child_scores))

    n_midband_sampled = len(midband_parent_stats)
    n_parents_sampled = len(sampled_parent_ids)

    lines.append("\n📊 MID-BAND [1.0, 2.0) ANALYSIS:")
    lines.append(f"   In DB: {n_midband_in_db} nodes in [1.0, 2.0)")
    if n_midband_in_db > 0:
        sampling_rate = n_midband_sampled / n_midband_in_db
        pct_slots = n_midband_sampled / n_parents_sampled if n_parents_sampled else 0.0
        lines.append(
            f"   Sampled: {n_midband_sampled}/{n_parents_sampled} parents (midband rate: {sampling_rate:.1%}, {pct_slots:.1%} of slots)"
        )
    else:
        lines.append("   No parents in [1.0, 2.0) sampled this step")

    if midband_parent_stats:
        all_child_scores: List[float] = []
        excellent_count = 0
        best_from_midband = -1e9
        for _, child_scores in midband_parent_stats:
            all_child_scores.extend(child_scores)
            excellent_count += sum(1 for s in child_scores if s >= EXCELLENT_THRESHOLD)
            if child_scores:
                best_from_midband = max(best_from_midband, max(child_scores))
        avg_child = sum(all_child_scores) / len(all_child_scores) if all_child_scores else 0.0
        lines.append(f"   When parent in [1.0, 2.0): max_child={best_from_midband:.4f} avg_child={avg_child:.4f}")
        lines.append(f"   Children >= {EXCELLENT_THRESHOLD}: {excellent_count} (from {len(all_child_scores)} total)")
    return lines


def _format_improvement_nodes(gym, data: List[List[Any]]) -> List[str]:
    lines: List[str] = []
    db = gym.database
    if not getattr(db, "programs", None):
        return lines

    improvement_entries: List[Dict[str, Any]] = []

    for group in data:
        if not group:
            continue
        samples: List[Any] = []
        for item in group:
            if hasattr(item, "metadata") and (item.metadata or {}).get("parent_program"):
                samples.append(item)
            elif isinstance(item, (list, tuple)):
                samples.extend(
                    s for s in item if hasattr(s, "metadata") and (s.metadata or {}).get("parent_program")
                )
        if not samples:
            continue

        parent = samples[0].metadata.get("parent_program")
        if not parent or not hasattr(parent, "id"):
            continue
        parent_id = parent.id
        parent_score = float((parent.metrics or {}).get("combined_score", -1e9))
        if parent_score < -999:
            continue

        child_scores = [s for s in (_get_sample_score(x) for x in samples) if s is not None]
        if not child_scores:
            continue
        sibling_avg = sum(child_scores) / len(child_scores)

        traj = _get_trajectory(db, parent_id)
        # 9 decimal places for scores (readable, still shows tiny gains vs .4f/.6f)
        _sf = ".9f"
        traj_str = " -> ".join(f"{pid}({format(s, _sf)})" for pid, s in traj)
        depth = len(traj) + 1

        eps = 1e-9
        for sc in sorted(child_scores, reverse=True):
            if sc <= parent_score + eps:
                continue
            improvement_entries.append(
                {
                    "score": sc,
                    "parent_score": parent_score,
                    "diff_parent": sc - parent_score,
                    "sibling_avg": sibling_avg,
                    "diff_avg": sc - sibling_avg,
                    "depth": depth,
                    "traj": traj_str + f" -> child({format(sc, _sf)})",
                    "n_siblings": len(child_scores),
                }
            )

    if not improvement_entries:
        return lines

    lines.append("\n📈 IMPROVEMENT NODES (score > parent):")
    for i, e in enumerate(sorted(improvement_entries, key=lambda x: -x["score"])[:20]):
        lines.append(
            f"   [{i+1}] score={format(e['score'], '.9f')} "
            f"(parent={format(e['parent_score'], '.9f')}, +{format(e['diff_parent'], '+.9f')})"
        )
        lines.append(f"       Trajectory: {e['traj']}  [depth={e['depth']} from init]")
        lines.append(
            f"       Siblings: n={e['n_siblings']} avg={format(e['sibling_avg'], '.9f')}  "
            f"this vs avg: {format(e['diff_avg'], '+.9f')}"
        )
    if len(improvement_entries) > 20:
        lines.append(f"   ... and {len(improvement_entries) - 20} more")
    return lines


def _frontier_enabled(gym, save_dir: Optional[str] = None) -> bool:
    sm = _get_search_method(gym, save_dir=save_dir)
    return "frontier" in (sm or "")


def _read_exp_yaml_text() -> str:
    path = os.environ.get("OPENEVOLVE_EXP_CONFIG", "") or ""
    if not path:
        return ""
    try:
        with open(path, "r", encoding="utf-8") as f:
            return f.read()
    except Exception:
        return ""


def _parse_simple_yaml_value(text: str, key: str) -> Optional[str]:
    if not text:
        return None
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if not line.startswith(f"{key}:"):
            continue
        v = line.split(":", 1)[1].strip()
        if v.startswith(("'", '"')) and v.endswith(("'", '"')) and len(v) >= 2:
            v = v[1:-1]
        return v
    return None


def _infer_search_method_from_save_dir(save_dir: Optional[str]) -> str:
    if not save_dir:
        return ""
    name = os.path.basename(save_dir.rstrip("/"))
    if "frontier" not in name:
        return ""
    for method in ("zetaevolve_frontier", "puct_frontier"):
        if method in name:
            return method
    return ""


def _get_search_method(gym, save_dir: Optional[str] = None) -> str:
    sm = getattr(getattr(gym, "config", None), "search_method", "")
    if sm:
        return sm
    return _parse_simple_yaml_value(_read_exp_yaml_text(), "search_method") or _infer_search_method_from_save_dir(save_dir)


def _iter_parent_groups(data: List[List[Any]]) -> List[Tuple[Any, List[Any]]]:
    groups: List[Tuple[Any, List[Any]]] = []
    for group in data:
        if not group:
            continue
        samples: List[Any] = []
        for item in group:
            if hasattr(item, "metadata") and (item.metadata or {}).get("parent_program"):
                samples.append(item)
            elif isinstance(item, (list, tuple)):
                samples.extend(
                    s for s in item if hasattr(s, "metadata") and (s.metadata or {}).get("parent_program")
                )
        if not samples:
            continue
        parent = samples[0].metadata.get("parent_program")
        if not parent or not hasattr(parent, "id"):
            continue
        groups.append((parent, samples))
    return groups


def write_train_log_simple(
    gym,
    data: List[List[Any]],
    rollout_id: int,
    save_dir: str,
    runtime_info: Optional[Dict[str, Any]] = None,
) -> None:
    """
    Append step summary to train_log_simple.txt under save_dir.
    Trajectory / improvement blocks always; frontier batch + DB_RANK_PRE when frontier mode.
    """
    os.makedirs(save_dir, exist_ok=True)
    path = os.path.join(save_dir, "train_log_simple.txt")
    lines: List[str] = [f"\n{'='*60}", f"Step {rollout_id}", f"{'='*60}"]

    try:
        exp_path = os.environ.get("OPENEVOLVE_EXP_CONFIG", "") or ""
        sm = _get_search_method(gym, save_dir=save_dir)
        db_cfg = getattr(getattr(gym, "config", None), "database", None)
        num_islands = getattr(db_cfg, "num_islands", None) if db_cfg is not None else None
        migration_rate = getattr(db_cfg, "migration_rate", None) if db_cfg is not None else None
        top_k_per_parent = getattr(db_cfg, "top_k_per_parent", None) if db_cfg is not None else None

        rn = (runtime_info or {}).get("run_name") or ""
        rbs = (runtime_info or {}).get("rollout_batch_size")
        nsp = (runtime_info or {}).get("n_samples_per_prompt")
        gpe = (runtime_info or {}).get("rollout_num_gpus_per_engine")
        ngn = (runtime_info or {}).get("num_gpus_per_node")
        tp = (runtime_info or {}).get("tensor_model_parallel_size")
        pp = (runtime_info or {}).get("pipeline_model_parallel_size")
        cp = (runtime_info or {}).get("context_parallel_size")

        cfg_line = (
            f"🧾 CFG run={rn or 'N/A'} "
            f"exp={exp_path or 'N/A'} "
            f"method={sm or 'N/A'} "
            f"islands={num_islands if num_islands is not None else 'N/A'} "
            f"mig={migration_rate if migration_rate is not None else 'N/A'} "
            f"topkpp={top_k_per_parent if top_k_per_parent is not None else 'N/A'} "
            f"bs={rbs if rbs is not None else 'N/A'} "
            f"nsp={nsp if nsp is not None else 'N/A'} "
            f"gpe={gpe if gpe is not None else 'N/A'} "
            f"gpu={ngn if ngn is not None else 'N/A'} "
            f"tp/pp/cp={tp if tp is not None else 'N/A'}/{pp if pp is not None else 'N/A'}/{cp if cp is not None else 'N/A'}"
        )
        lines.append("")
        lines.append(cfg_line)
    except Exception:
        pass

    db = gym.database
    programs = getattr(db, "programs", {}) or {}
    if programs:
        scores: List[float] = []
        generations: List[int] = []
        n_no_combined = 0
        n_bad_type = 0
        n_not_valid_score = 0
        for _, p in programs.items():
            m = (p.metrics or {}) if getattr(p, "metrics", None) else {}
            sc = m.get("combined_score")
            if sc is None:
                n_no_combined += 1
                continue
            if not _is_num(sc):
                n_bad_type += 1
                continue
            fv = float(sc)
            if not _combined_score_is_train_log_valid(sc):
                n_not_valid_score += 1
                continue
            scores.append(fv)
            generations.append(getattr(p, "generation", 0))

        if scores:
            gen_counts: Dict[int, int] = {}
            for g in generations:
                gen_counts[g] = gen_counts.get(g, 0) + 1
            lines.append("\n📊 SCORE SUMMARY:")
            lines.append(f"   Total: {len(programs)}, Valid: {len(scores)}")
            if n_no_combined or n_bad_type or n_not_valid_score:
                lines.append(
                    f"   (excluded from Valid: no_combined_score={n_no_combined}, "
                    f"non_numeric_combined_score={n_bad_type}, "
                    f"combined_score<={SCORE_SUMMARY_VALID_MIN} [errors/timeouts/penalties]={n_not_valid_score})"
                )
            lines.append(f"   Range: {min(scores):.4f} - {max(scores):.4f}, Avg: {sum(scores)/len(scores):.4f}")
            lines.append("   Gen dist: " + ", ".join(f"Gen{k}:{v}" for k, v in sorted(gen_counts.items())))
            if len(scores) >= 5:
                ss = sorted(scores, reverse=True)
                lines.append(f"   Top5: {[f'{x:.4f}' for x in ss[:5]]}")
            try:
                stats = db.get_island_stats()
                island_str = " | ".join(
                    f"I{i}:{s['population_size']} best={s['best_score']:.2f}" for i, s in enumerate(stats[:10])
                )
                lines.append(f"   Islands: {island_str}")
            except Exception:
                pass

            if _frontier_enabled(gym, save_dir=save_dir):
                lines.append("")
                lines.append(
                    f"[Frontier] Programs: total={len(scores)}, valid={len(scores)}, "
                    f"range=[{min(scores):.6f}, {max(scores):.6f}], avg={sum(scores)/len(scores):.6f}"
                )
                try:
                    scored = []
                    for pid, p in programs.items():
                        m = (p.metrics or {}) if getattr(p, "metrics", None) else {}
                        sc = m.get("combined_score")
                        if _combined_score_is_train_log_valid(sc):
                            scored.append((pid, float(sc)))
                    scored.sort(key=lambda t: t[1], reverse=True)
                    top_vs = [f"{pid[:8]}:{val:.6f}" for pid, val in scored[:5]]
                    lines.append(f"[Frontier] Top-5 by V(s): {', '.join(top_vs)}")
                except Exception:
                    pass
                sib_log = getattr(gym, "_last_exclusive_siblings_log", None)
                if isinstance(sib_log, dict):
                    res = sib_log.get("result")
                    meth = sib_log.get("method", "")
                    bs = sib_log.get("batch_size", "?")
                    if res == "applied":
                        lines.append(
                            f"[Frontier][SIBLING_BLOCK] {meth}: applied "
                            f"(≤1 program per direct parent_id in parent batch, batch_size={bs})"
                        )
                    elif res == "fallback":
                        pl = sib_log.get("picked_len", "?")
                        lines.append(
                            f"[Frontier][SIBLING_BLOCK] {meth}: fallback — unconstrained top-k "
                            f"(not enough unique parent_id groups: greedy picked {pl}/{bs})"
                        )
                    elif res == "config_off":
                        lines.append(
                            f"[Frontier][SIBLING_BLOCK] {meth}: off "
                            f"(search_exclusive_siblings=false, batch_size={bs})"
                        )
                    elif res == "error":
                        det = sib_log.get("detail", "")
                        lines.append(
                            f"[Frontier][SIBLING_BLOCK] {meth}: error (sibling step failed; using prior top-k) "
                            f"detail={det[:200]}"
                        )
                batch = getattr(gym, "_last_frontier_parent_batch", None)
                if isinstance(batch, list) and batch:
                    tag = _get_search_method(gym, save_dir=save_dir)
                    tag = tag or "frontier"
                    try:
                        parent_groups = _iter_parent_groups(data)
                        sampled_ids = [p.id for (p, _s) in parent_groups]
                        sampled_ids8 = [pid[:8] for pid in sampled_ids]
                        batch_ids8 = [str(e.get("parent", ""))[:8] for e in batch if isinstance(e, dict)]
                        lines.append(f"[Frontier][BATCH] preselected={len(batch_ids8)} sampled={len(sampled_ids8)}")
                        if sampled_ids8:
                            lines.append(f"[Frontier][SAMPLED_PARENTS] {', '.join(sampled_ids8)}")
                        if sampled_ids8 and batch_ids8 and set(sampled_ids8) != set(batch_ids8):
                            only_in_batch = [x for x in batch_ids8 if x not in set(sampled_ids8)]
                            only_in_sampled = [x for x in sampled_ids8 if x not in set(batch_ids8)]
                            if only_in_batch:
                                lines.append(f"[Frontier][MISMATCH] only_in_batch: {', '.join(only_in_batch[:50])}")
                            if only_in_sampled:
                                lines.append(f"[Frontier][MISMATCH] only_in_sampled: {', '.join(only_in_sampled[:50])}")
                    except Exception as ex:
                        lines.append(f"[Frontier][ERR] sampled_parent_check_failed: {ex}")

                    for e in batch:
                        try:
                            vc = ""
                            if isinstance(e, dict):
                                if e.get("visit") is not None:
                                    ve = e.get("visit_eff")
                                    if ve is not None:
                                        vc = f"visit={e.get('visit')} visit_eff={ve}"
                                    else:
                                        vc = f"visit={e.get('visit')}"
                                elif e.get("visit_count") is not None:
                                    vraw = e.get("visit_count")
                                    ve = max(0, int(vraw) - 1) if vraw is not None else None
                                    if ve is not None:
                                        vc = f"visit={vraw} visit_eff={ve}"
                                    else:
                                        vc = f"visit={e.get('visit_count')}"
                            lines.append(
                                f"[{tag}] parent={e['parent']} V={e['V']:.6f} frontier={e['frontier']:.6f} "
                                f"{vc} delta_max={e['delta_max']:.6f} stagnation_rounds={e['stagnation_rounds']}"
                            )
                        except Exception as ex:
                            lines.append(f"[Frontier][ERR] render_batch_entry_failed: {ex}")

                try:
                    sm_full = _get_search_method(gym, save_dir=save_dir)
                    if "frontier" in (sm_full or ""):
                        pre_rank = getattr(gym, "_last_frontier_db_rank_pre", None)
                        if isinstance(pre_rank, list) and pre_rank:
                            lines.append("")
                            lines.append(
                                f"[Frontier][DB_RANK_PRE] method={sm_full or 'frontier'} n={len(pre_rank)} "
                                f"(selection-time pre-state)"
                            )

                            cap = 50
                            batch_ids8 = set()
                            if isinstance(batch, list) and batch:
                                try:
                                    batch_ids8 = {str(e.get("parent", ""))[:8] for e in batch if isinstance(e, dict)}
                                except Exception:
                                    batch_ids8 = set()

                            shown = 0
                            for e in pre_rank:
                                try:
                                    pid8 = str(e.get("pid", ""))[:8]
                                    if batch_ids8 and pid8 in batch_ids8:
                                        continue
                                    shown += 1
                                    lines.append(
                                        f"  #{shown:04d} {pid8} V={float(e.get('V', 0.0)):.6f} "
                                        f"frontier={float(e.get('frontier', 0.0)):.6f} "
                                        f"visit_count={int(e.get('visit_count', 0) or 0)} "
                                        f"visit_eff={int(e.get('visit_eff', 0) or 0)} "
                                        f"delta_max={float(e.get('delta_max', 0.0)):.6f} "
                                        f"stagnation_rounds={int(e.get('stagnation_rounds', 0) or 0)}"
                                    )
                                    if shown >= max(0, cap - (len(batch) if isinstance(batch, list) else 0)):
                                        break
                                except Exception:
                                    continue
                except Exception as ex:
                    lines.append(f"[Frontier][ERR] db_rank_pre_failed: {ex}")

        else:
            # No program passed Valid filter — still log why Total >> Valid
            lines.append("\n📊 SCORE SUMMARY:")
            lines.append(f"   Total: {len(programs)}, Valid: 0")
            lines.append(
                f"   (excluded from Valid: no_combined_score={n_no_combined}, "
                f"non_numeric_combined_score={n_bad_type}, "
                f"combined_score<={SCORE_SUMMARY_VALID_MIN} [errors/timeouts/penalties]={n_not_valid_score})"
            )

    try:
        lines.extend(_compute_midband_stats(gym, data))
    except Exception:
        pass
    try:
        lines.extend(_format_improvement_nodes(gym, data))
    except Exception:
        pass

    lines.append("")
    with open(path, "a", encoding="utf-8") as f:
        f.write("\n".join(lines))
