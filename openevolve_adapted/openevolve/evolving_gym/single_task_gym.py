import asyncio
import copy
import os
import random
import uuid
import time
import logging
from typing import Any, Dict, Optional, Set, Tuple

from openevolve.config import Config, load_config
from openevolve.database import Program, ProgramDatabase
from openevolve.prompt.sampler import PromptSampler
from openevolve.evaluator import Evaluator
from openevolve.iteration import Result
from openevolve.utils.code_utils import (
    apply_diff,
    extract_diffs,
    format_diff_summary,
    extract_code_language,
    check_code_identical
)
from openevolve.modular_utils.error_constants import ErrorCodes, ErrorMessages
from openevolve.modular_utils.score_transform import create_score_transform_config_from_dict
from openevolve.utils.metrics_utils import create_evaluation_metrics
from openevolve.utils.performance_utils import timed_async_operation

logger = logging.getLogger(__name__)


class SingleTaskEvolvingGym:
    """
    Evolving gym for single-task RL-style batching.

    Key features
    - Uses asyncio.Semaphore to limit concurrent evaluations;
    - Added concurrent lock and TTL/capacity limits for prompt debug cache to avoid race conditions and memory growth.
    - Evaluation supports timeout (read from config, default 300s).
    - Result return type changed to Optional[Result]
    """

    # Prompt debug cache strategy
    _TEMP_PROMPT_TTL_SEC = 300          # Temporary keys live for 5 minutes
    _PROMPT_CACHE_MAX = 5000            # Max 5000 entries (including temporary + permanent items)

    @staticmethod
    def _apply_experiment_overrides(cfg: Config) -> None:
        """
        Merge frontier experiment fields from OPENEVOLVE_EXP_CONFIG (small YAML subset parser).
        Task defaults can be overridden by the selected paper configuration.
        """
        exp_path = os.environ.get("OPENEVOLVE_EXP_CONFIG", "") or ""
        if not exp_path:
            return
        try:
            with open(exp_path, "r", encoding="utf-8") as f:
                text = f.read()
        except Exception:
            return

        def _get_str(key: str) -> Optional[str]:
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

        def _get_float(key: str) -> Optional[float]:
            v = _get_str(key)
            if v is None:
                return None
            try:
                return float(v)
            except Exception:
                return None

        def _get_bool(key: str) -> Optional[bool]:
            v = _get_str(key)
            if v is None:
                return None
            s = v.strip().lower()
            if s in ("1", "true", "yes", "on"):
                return True
            if s in ("0", "false", "no", "off"):
                return False
            return None

        if _get_bool("search_use_elite_quota") or _get_float("search_delta_bonus_mult") not in (None, 1.0):
            raise ValueError("This configuration requests a selector option outside the paper settings.")

        sm = _get_str("search_method")
        if sm and sm not in ("zetaevolve_frontier", "puct_frontier"):
            raise ValueError(f"Unsupported search_method {sm!r}. Use a configuration from configs/paper/.")
        if sm:
            cfg.search_method = sm
        decay_mode = _get_str("search_decay_mode")
        if decay_mode:
            cfg.search_decay_mode = decay_mode
        for k_attr, k_yaml in [
            ("search_alpha", "search_alpha"),
            ("search_beta", "search_beta"),
            ("search_rho_s", "search_rho_s"),
            ("search_rho_delta", "search_rho_delta"),
            ("search_decay_k", "search_decay_k"),
            ("prompt_history_window", "prompt_history_window"),
        ]:
            if k_attr == "prompt_history_window":
                vv = _get_str(k_yaml)
                if vv is not None:
                    try:
                        setattr(cfg, k_attr, int(float(vv)))
                    except Exception:
                        pass
                continue
            v = _get_float(k_yaml)
            if v is not None:
                setattr(cfg, k_attr, v)

        # Env override for ablation (takes precedence over yaml)
        env_hist = os.environ.get("PROMPT_HISTORY_WINDOW", "").strip()
        if env_hist != "":
            try:
                cfg.prompt_history_window = int(env_hist)
            except Exception:
                pass

        exclusive_siblings = _get_bool("search_exclusive_siblings")
        if exclusive_siblings is not None:
            cfg.search_exclusive_siblings = exclusive_siblings
        use_stag = _get_bool("search_use_stagnation_decay")
        if use_stag is not None:
            cfg.search_use_stagnation_decay = use_stag
        use_current = _get_bool("search_use_current_decay")
        if use_current is not None:
            cfg.search_use_current_decay = use_current
        use_delta = _get_bool("search_use_delta")
        if use_delta is not None:
            cfg.search_use_delta = use_delta
        # Simple stagnation-aware PUCT variants (matched controls)
        puct_qdecay = _get_bool("search_puct_q_expansion_decay")
        if puct_qdecay is not None:
            cfg.search_puct_q_expansion_decay = puct_qdecay
        puct_pstag = _get_bool("search_puct_p_stag_decay")
        if puct_pstag is not None:
            cfg.search_puct_p_stag_decay = puct_pstag

        in_db = False
        for raw in text.splitlines():
            if not raw.strip() or raw.lstrip().startswith("#"):
                continue
            if raw.strip() == "database:":
                in_db = True
                continue
            if in_db:
                if not raw.startswith((" ", "\t")):
                    in_db = False
                    continue
                line = raw.strip()
                if ":" not in line:
                    continue
                k, v = line.split(":", 1)
                k = k.strip()
                v = v.strip()
                if v.startswith(("'", '"')) and v.endswith(("'", '"')) and len(v) >= 2:
                    v = v[1:-1]
                if k in ("num_islands", "migration_interval", "top_k_per_parent", "init_top_k_first_rollout", "puct_topk_children"):
                    try:
                        setattr(cfg.database, k, int(float(v)))
                    except Exception:
                        pass
                elif k in ("migration_rate", "puct_c"):
                    try:
                        setattr(cfg.database, k, float(v))
                    except Exception:
                        pass
                elif k in (
                    "top_k_per_parent_per_prompt_slot",
                    "slot_topk_first_rollout",
                    "enforce_parent_worst_child_gate",
                    "puct_enable",
                    "puct_lineage_block",
                ):
                    s = v.strip().lower()
                    if s in ("1", "true", "yes", "on"):
                        setattr(cfg.database, k, True)
                    elif s in ("0", "false", "no", "off"):
                        setattr(cfg.database, k, False)

    def __init__(self,
                 initial_program_path: str,
                 evaluation_file: str,
                 config_path: Optional[str] = None,
                 config: Optional[Config] = None,
                 max_concurrent_evaluations: int = 4,
                 log_prompts: bool = True,
                 lazy_output_penalty_level: int = 2,
                 database_reinit_ratio: float = 0.0,
                 smallest_restart_step: int = 0,
                 largest_restart_step: int = None,
                 add_historical_programs: int = 0,
                 reward_process_type: str = "original_reward",
                 seed: Optional[int] = None):
        """
        Initialize gym (no I/O or async evaluation; trigger initial evaluation via initialize/create)

        Args:
            initial_program_path: Path to initial program file
            evaluation_file: Path to evaluator file
            config_path: Optional config file path
            config: Optional config object
            max_concurrent_evaluations: Maximum concurrent evaluations allowed
            log_prompts: Whether to log prompt/debug info
            lazy_output_penalty_level: Lazy output penalty level (0=no penalty, 1=check parent, 2=check database)
            database_reinit_ratio: Database reinit ratio (0.0 disables reinit)
            smallest_restart_step: Minimum steps between reinitializations
            largest_restart_step: Maximum steps between reinitializations (None for infinity)
            add_historical_programs: Number of historical programs to add after reinit
            reward_process_type: Reward processing type (original_reward, rl_normalized_reward, format_reward, validation_reward, improve_reward)
            seed: Random seed for reproducibility (overrides config.random_seed if provided)
        """
        # Load configuration
        if config is not None:
            self.config = config
        else:
            self.config = load_config(config_path)

        self._apply_experiment_overrides(self.config)

        # Resolve task evaluator.py for optional Ada-aligned prompt injection.
        try:
            from openevolve.prompt.ada_aligned_context import (
                align_ada_context_enabled,
                resolve_task_evaluator_py,
            )

            ev_py = resolve_task_evaluator_py(evaluation_file)
            if ev_py is not None:
                self.config.prompt.evaluator_code_path = str(ev_py)
            if align_ada_context_enabled(self.config.prompt):
                print(
                    f"[SingleTaskEvolvingGym] align_ada_context=ON "
                    f"(evaluator={self.config.prompt.evaluator_code_path})"
                )
        except Exception:
            pass

        try:
            sm0 = getattr(self.config, "search_method", "") or ""
            if sm0 in (
                "zetaevolve_frontier",
                "puct_frontier",
            ):
                if getattr(self.config.database, "top_k_per_parent", None) is None:
                    setattr(self.config.database, "top_k_per_parent", 2)
        except Exception:
            pass

        try:
            sm = getattr(self.config, "search_method", "") or ""
            exp_path = os.environ.get("OPENEVOLVE_EXP_CONFIG", "") or ""
            if exp_path and "frontier" in exp_path and sm and "frontier" not in sm:
                logger.warning(
                    f"[EvolvingGym] OPENEVOLVE_EXP_CONFIG={exp_path} but config.search_method='{sm}'. "
                    "Experiment yaml may not be merged correctly in this worker."
                )
        except Exception:
            pass

        # Seed parameter takes priority over config.random_seed
        if seed is not None:
            self.config.random_seed = seed
            print(f"[SingleTaskEvolvingGym] Override config random_seed with seed={seed}")

        # Load initial program
        self.initial_program_path = initial_program_path
        with open(initial_program_path, 'r') as f:
            self.initial_program_code = f.read()
        if not self.config.language:
            self.config.language = extract_code_language(self.initial_program_code) or "python"

        # Initialize components
        self.prompt_sampler = PromptSampler(self.config.prompt)

        if self.config.random_seed is not None:
            self.config.database.random_seed = self.config.random_seed
        self.database = ProgramDatabase(self.config.database)

        # Pass reinit_ratio to database
        self.database.reinit_ratio = database_reinit_ratio

        # Set reinitialization step control
        self.database.smallest_restart_step = smallest_restart_step
        self.database.largest_restart_step = largest_restart_step if largest_restart_step is not None else float('inf')
        self.add_historical_programs = add_historical_programs

        self.evaluator = Evaluator(
            self.config.evaluator,
            evaluation_file,
            database=self.database,
        )

        # Concurrency control
        self.max_concurrent_evaluations = max_concurrent_evaluations
        self._evaluation_semaphore = asyncio.Semaphore(max_concurrent_evaluations)

        # Lazy output penalty configuration
        self.lazy_output_penalty_level = lazy_output_penalty_level

        # Reward processing configuration
        self.reward_process_type = reward_process_type

        # Prompt debug data
        self.log_prompts = log_prompts
        self._program_prompts: Optional[Dict[str, dict]] = {} if log_prompts else None
        self._prompts_lock = asyncio.Lock()  # Protect concurrent writes to _program_prompts

        output_str = (
            f"Initial program loaded from {initial_program_path}, "
            f"language={self.config.language}, "
            f"max_concurrent_evaluations={max_concurrent_evaluations}, "
            f"log_prompts={log_prompts}, "
            f"lazy_output_penalty_level={lazy_output_penalty_level}, "
            f"random_seed={self.config.random_seed}"
        )
        # logger.info(output_str)
        print(output_str)

        # Initial evaluation state
        self._initial_program_id = str(uuid.uuid4())
        self._initialized = False 

        # Optional recorder
        self._recorder = None

        # Preselect rollout parents for frontier search.
        self._frontier_parent_queue: list = []
        self._last_frontier_parent_batch: list = []
        self._frontier_parent_state: Dict[str, dict] = {}
        self._last_frontier_db_rank_pre: list = []
        # Used by database.py to detect "init rollout batch" for special top-k handling.
        # In particular, database keeps only init_top_k_first_rollout for root parents
        # when any child.iteration_found == 0.
        self._current_rollout_id: int = -1
        # Set each successful begin_rollout (frontier path) for train_log_simple / debugging.
        self._last_exclusive_siblings_log: Optional[dict] = None

        # Initialize score_transform_config for consistent metrics creation
        self.score_transform_config = create_score_transform_config_from_dict(self.config.to_dict())
        print(f"Initialized score_transform_config: {self.score_transform_config.__dict__ if self.score_transform_config else None}")

    def begin_rollout(self, rollout_id: int, batch_size: int) -> None:
        """
        Pre-select frontier parents for this rollout (global top-batch_size by frontier score).

        ``top_ids`` is ``sorted(...)[:batch_size]``, so if the DB has
        fewer than ``batch_size`` programs (e.g. only init), the queue is shorter and remaining
        slots use ``database.sample()`` in ``problem_generator`` (with one program, that is
        still the init parent in practice).
        """
        self._frontier_parent_queue = []
        self._last_frontier_parent_batch = []
        self._last_frontier_db_rank_pre = []
        self._current_rollout_id = int(rollout_id)
        self._last_exclusive_siblings_log = None

        search_method = getattr(self.config, "search_method", "") or ""
        if not search_method:
            try:
                exp_path = os.environ.get("OPENEVOLVE_EXP_CONFIG", "") or ""
                if exp_path and os.path.exists(exp_path):
                    with open(exp_path, "r", encoding="utf-8") as f:
                        for raw in f.read().splitlines():
                            line = raw.strip()
                            if not line or line.startswith("#"):
                                continue
                            if line.startswith("search_method:"):
                                v = line.split(":", 1)[1].strip()
                                if v.startswith(("'", '"')) and v.endswith(("'", '"')) and len(v) >= 2:
                                    v = v[1:-1]
                                search_method = v
                                break
            except Exception:
                pass

        if search_method == "puct_frontier":
            if batch_size <= 0 or not getattr(self.database, "programs", None):
                return
            candidate_ids = list(self.database.programs.keys())
            puct_c = float(getattr(self.config.database, "puct_c", 1.0) or 1.0)
            lineage_block = bool(getattr(self.config.database, "puct_lineage_block", True))
            # Simple stagnation-aware PUCT ablation flags (both default False = vanilla PUCT).
            puct_qdecay = bool(getattr(self.config, "search_puct_q_expansion_decay", False))
            puct_pstag = bool(getattr(self.config, "search_puct_p_stag_decay", False))
            decay_rho = float(getattr(self.config, "search_rho_s", 0.96) or 0.96)
            decay_k = float(getattr(self.config, "search_decay_k", 0.1) or 0.1)
            stag_map: Optional[Dict[str, int]] = None
            if puct_pstag:
                # Lineage stagnation (tree-semantic) is maintained in _frontier_parent_state;
                # initialize lazily for all current candidates.
                self.ensure_frontier_state_initialized_for_programs(candidate_ids)
                stag_map = {
                    pid: int(
                        (self._frontier_parent_state.get(pid) or {}).get("stagnation_rounds", 0)
                        or 0
                    )
                    for pid in candidate_ids
                }
            picked: list = []
            try:
                if (
                    search_method == "puct_frontier"
                    and bool(getattr(self.config, "search_exclusive_siblings", False))
                ):
                    ranked = self.database.puct_ranked_ids(
                        candidate_ids=candidate_ids,
                        puct_c=puct_c,
                        q_expansion_decay=puct_qdecay,
                        p_stag_decay=puct_pstag,
                        decay_rho=decay_rho,
                        decay_k=decay_k,
                        search_step=max(1, int(rollout_id) + 1),
                        stag_map=stag_map,
                    )
                    children_map = (
                        self.database._puct_build_children_map() if lineage_block else {}
                    )
                    blocked: Set[str] = set()
                    used_parent_groups: Set[object] = set()
                    for pid in ranked:
                        if lineage_block and pid in blocked:
                            continue
                        prog = self.database.programs.get(pid)
                        grp = getattr(prog, "parent_id", None) if prog is not None else None
                        grp_key = grp if grp is not None else ("__root__", pid)
                        if grp_key in used_parent_groups:
                            continue
                        picked.append(pid)
                        used_parent_groups.add(grp_key)
                        if lineage_block:
                            blocked.update(
                                self.database._puct_get_full_lineage(pid, children_map)
                            )
                        if len(picked) >= batch_size:
                            break
                    if len(picked) < batch_size:
                        picked = ranked[:batch_size]
                else:
                    picked = self.database.puct_select_batch(
                        num_states=batch_size,
                        candidate_ids=candidate_ids,
                        lineage_block=lineage_block,
                        puct_c=puct_c,
                        q_expansion_decay=puct_qdecay,
                        p_stag_decay=puct_pstag,
                        decay_rho=decay_rho,
                        decay_k=decay_k,
                        search_step=max(1, int(rollout_id) + 1),
                        stag_map=stag_map,
                    )
            except Exception:
                picked = []
            if picked:
                self._frontier_parent_queue = list(picked)
            return

        if search_method != "zetaevolve_frontier":
            return
        if batch_size <= 0 or not getattr(self.database, "programs", None):
            return

        candidate_ids = list(self.database.programs.keys())
        try:
            from openevolve.frontier import (
                FrontierNode,
                compute_zetaevolve_scores,
            )
        except Exception:
            return

        alpha = float(getattr(self.config, "search_alpha", 1.0) or 1.0)
        beta = float(getattr(self.config, "search_beta", 0.5) or 0.5)

        nodes: Dict[str, FrontierNode] = {}
        for pid in candidate_ids:
            prog = self.database.programs.get(pid)
            if prog is None:
                continue
            v = float((prog.metrics or {}).get("combined_score", 0.0))
            st = self._frontier_parent_state.get(pid)
            if st is None:
                self._ensure_frontier_state_initialized(pid)
                st = self._frontier_parent_state.get(pid)
            if st is None:
                st = {"visit_count": 0, "delta_max": 0.0, "stagnation_rounds": 0}
            nodes[pid] = FrontierNode(
                id=pid,
                parent_id=getattr(prog, "parent_id", None),
                value=v,
                visit_count=int(st.get("visit_count", 0) or 0),
                delta_max=float(st.get("delta_max", 0.0) or 0.0),
                stagnation_rounds=int(st.get("stagnation_rounds", 0) or 0),
            )

        if not nodes:
            return

        T_roll = float(max(1, int(self._current_rollout_id) + 1))
        try:
            rho_s = float(getattr(self.config, "search_rho_s", 0.96) or 0.96)
            rho_d = float(getattr(self.config, "search_rho_delta", 0.96) or 0.96)
            decay_k = float(getattr(self.config, "search_decay_k", 0.1) or 0.1)
        except Exception:
            rho_s, rho_d, decay_k = 0.96, 0.96, 0.1
        decay_mode = str(getattr(self.config, "search_decay_mode", "rho") or "rho")
        use_stagnation_decay = bool(getattr(self.config, "search_use_stagnation_decay", True))
        use_current_decay = bool(getattr(self.config, "search_use_current_decay", True))
        use_delta = bool(getattr(self.config, "search_use_delta", True))
        scores = compute_zetaevolve_scores(
            nodes,
            list(nodes.keys()),
            alpha=alpha,
            beta=beta,
            rho_s=rho_s,
            rho_delta=rho_d,
            k=decay_k,
            T=T_roll,
            decay_mode=decay_mode,
            use_stagnation_decay=use_stagnation_decay,
            use_current_decay=use_current_decay,
            use_delta=use_delta,
        )
        ranked_all = sorted(nodes, key=scores.__getitem__, reverse=True)
        top_ids = ranked_all[:batch_size]

        # Optional sibling blocking.
        # Rule: if a node is chosen, none of its siblings (same parent_id) can be chosen.
        # Apply only when we can still fill the entire batch under the constraint; otherwise
        # fall back to the existing selection for this rollout step.
        if bool(getattr(self.config, "search_exclusive_siblings", False)):
            try:
                picked: list = []
                used_parent_groups: Set[object] = set()
                for pid in ranked_all:
                    n = nodes.get(pid)
                    if n is None:
                        continue
                    grp = getattr(n, "parent_id", None)
                    # Important: treat root programs (parent_id=None) as distinct groups.
                    # Otherwise all roots would be considered "siblings" and we'd allow only one root.
                    grp_key = grp if grp is not None else ("__root__", pid)
                    if grp_key in used_parent_groups:
                        continue
                    picked.append(pid)
                    used_parent_groups.add(grp_key)
                    if len(picked) >= batch_size:
                        break

                if len(picked) >= batch_size:
                    top_ids = picked[:batch_size]
                    logger.info(f"[{search_method}] exclusive_siblings enabled for this rollout batch")
                    self._last_exclusive_siblings_log = {
                        "method": search_method,
                        "result": "applied",
                        "batch_size": int(batch_size),
                    }
                else:
                    logger.info(
                        f"[{search_method}] exclusive_siblings skipped (insufficient unique parent_id groups); "
                        "falling back to default selection"
                    )
                    self._last_exclusive_siblings_log = {
                        "method": search_method,
                        "result": "fallback",
                        "batch_size": int(batch_size),
                        "picked_len": int(len(picked)),
                    }
            except Exception as _sib_ex:
                # Conservative: never break rollout selection due to this optional constraint.
                self._last_exclusive_siblings_log = {
                    "method": search_method,
                    "result": "error",
                    "batch_size": int(batch_size),
                    "detail": repr(_sib_ex),
                }
        else:
            self._last_exclusive_siblings_log = {
                "method": search_method,
                "result": "config_off",
                "batch_size": int(batch_size),
            }

        try:
            top50 = ranked_all[:50]
            self._last_frontier_db_rank_pre = []
            for pid in top50:
                n = nodes[pid]
                self._last_frontier_db_rank_pre.append(
                    {
                        "pid": pid[:8],
                        "V": float(n.value),
                        "frontier": float(scores.get(pid, 0.0)),
                        "visit_count": int(n.visit_count),
                        "visit_eff": max(0, int(n.visit_count) - 1),
                        "delta_max": float(n.delta_max),
                        "stagnation_rounds": int(n.stagnation_rounds),
                    }
                )
        except Exception:
            self._last_frontier_db_rank_pre = []

        self._frontier_parent_queue = list(top_ids)
        self._last_frontier_parent_batch = [
            {
                "parent": pid[:8],
                "V": float(nodes[pid].value),
                "frontier": float(scores.get(pid, 0.0)),
                "visit": int(nodes[pid].visit_count),
                "visit_eff": max(0, int(nodes[pid].visit_count) - 1),
                "delta_max": float(nodes[pid].delta_max),
                "stagnation_rounds": int(nodes[pid].stagnation_rounds),
            }
            for pid in top_ids
        ]

    def _ensure_frontier_state_initialized(self, pid: str, _depth: int = 0) -> None:
        if not pid or pid in self._frontier_parent_state:
            return
        if _depth > 128:
            self._frontier_parent_state[pid] = {"visit_count": 0, "delta_max": 0.0, "stagnation_rounds": 0}
            return

        prog = self.database.programs.get(pid) if getattr(self, "database", None) is not None else None
        if prog is None:
            self._frontier_parent_state[pid] = {"visit_count": 0, "delta_max": 0.0, "stagnation_rounds": 0}
            return

        st = {"visit_count": 0, "delta_max": 0.0, "stagnation_rounds": 0}
        parent_id = getattr(prog, "parent_id", None)
        try:
            v_self = float((getattr(prog, "metrics", None) or {}).get("combined_score", 0.0))
        except Exception:
            v_self = 0.0
        if not parent_id:
            st["path_best_score"] = v_self
            self._frontier_parent_state[pid] = st
            return

        parent_prog = self.database.programs.get(parent_id)
        if parent_prog is None:
            self._frontier_parent_state[pid] = st
            return

        if parent_id not in self._frontier_parent_state:
            self._ensure_frontier_state_initialized(parent_id, _depth=_depth + 1)
        parent_st = self._frontier_parent_state.get(parent_id) or {"stagnation_rounds": 0}
        parent_stag = int(parent_st.get("stagnation_rounds", 0) or 0)

        try:
            v_parent = float((getattr(parent_prog, "metrics", None) or {}).get("combined_score", 0.0))
        except Exception:
            v_parent = 0.0
        parent_path_best = float(parent_st.get("path_best_score", v_parent) or v_parent)
        st["stagnation_rounds"] = 0 if (v_self > parent_path_best) else (parent_stag + 1)
        st["path_best_score"] = max(parent_path_best, v_self)
        self._frontier_parent_state[pid] = st

    def ensure_frontier_state_initialized_for_programs(self, program_ids: list) -> None:
        for pid in program_ids or []:
            try:
                self._ensure_frontier_state_initialized(pid)
            except Exception:
                pass

    def update_frontier_state_after_rollout(self, data: list) -> None:
        try:
            search_method = getattr(self.config, "search_method", "") or ""
        except Exception:
            return

        # PUCT visit/update from rollout samples (counts parent usage even if children are later filtered).
        if search_method == "puct_frontier":
            def _child_score(sample: object) -> Optional[float]:
                try:
                    r = getattr(sample, "reward", None)
                    if isinstance(r, (int, float)) and not isinstance(r, bool):
                        return float(r)
                    if isinstance(r, dict):
                        if isinstance(r.get("metrics"), dict):
                            v0 = r["metrics"].get("combined_score")
                            if isinstance(v0, (int, float)) and not isinstance(v0, bool):
                                return float(v0)
                        v = r.get("combined_score", r.get("reward"))
                        if isinstance(v, (int, float)) and not isinstance(v, bool):
                            return float(v)
                except Exception:
                    pass
                try:
                    m = (getattr(sample, "metadata", None) or {}).get("metrics", {})
                    if isinstance(m, dict):
                        v = m.get("combined_score")
                        if isinstance(v, (int, float)) and not isinstance(v, bool):
                            return float(v)
                except Exception:
                    pass
                return None

            groups: Dict[str, tuple] = {}
            for group in data or []:
                if not group:
                    continue
                seen_parents_in_group = set()
                for item in group:
                    samples = []
                    if hasattr(item, "metadata") and (item.metadata or {}).get("parent_program"):
                        samples.append(item)
                    elif isinstance(item, (list, tuple)):
                        for s in item:
                            if hasattr(s, "metadata") and (s.metadata or {}).get("parent_program"):
                                samples.append(s)
                    for s in samples:
                        parent = (s.metadata or {}).get("parent_program")
                        if not parent or not hasattr(parent, "id"):
                            continue
                        pid = parent.id
                        sc = _child_score(s)
                        if pid not in groups:
                            groups[pid] = (parent, ([] if sc is None else [sc]), 0)
                        else:
                            if sc is not None:
                                groups[pid][1].append(sc)
                        if pid not in seen_parents_in_group:
                            seen_parents_in_group.add(pid)
                            groups[pid] = (groups[pid][0], groups[pid][1], int(groups[pid][2]) + 1)

            for pid, (_parent, child_scores, sampled_count) in groups.items():
                best_child = max(child_scores) if child_scores else None
                try:
                    self.database.puct_record_rollout(str(pid), best_child, visits=max(1, int(sampled_count)))
                except Exception:
                    pass
            return

        # Existing frontier logic
        if "frontier" not in search_method:
            return

        def _child_score(sample: object) -> Optional[float]:
            try:
                r = getattr(sample, "reward", None)
                if isinstance(r, (int, float)) and not isinstance(r, bool):
                    return float(r)
                if isinstance(r, dict):
                    if isinstance(r.get("metrics"), dict):
                        v0 = r["metrics"].get("combined_score")
                        if isinstance(v0, (int, float)) and not isinstance(v0, bool):
                            return float(v0)
                    v = r.get("combined_score", r.get("reward"))
                    if isinstance(v, (int, float)) and not isinstance(v, bool):
                        return float(v)
            except Exception:
                pass
            try:
                m = (getattr(sample, "metadata", None) or {}).get("metrics", {})
                if isinstance(m, dict):
                    v = m.get("combined_score")
                    if isinstance(v, (int, float)) and not isinstance(v, bool):
                        return float(v)
            except Exception:
                pass
            return None

        groups: Dict[str, tuple] = {}
        for group in data or []:
            if not group:
                continue
            # Count visit by prompt-group occurrence, not by expanded n_samples.
            seen_parents_in_group = set()
            for item in group:
                samples = []
                if hasattr(item, "metadata") and (item.metadata or {}).get("parent_program"):
                    samples.append(item)
                elif isinstance(item, (list, tuple)):
                    for s in item:
                        if hasattr(s, "metadata") and (s.metadata or {}).get("parent_program"):
                            samples.append(s)
                for s in samples:
                    parent = (s.metadata or {}).get("parent_program")
                    if not parent or not hasattr(parent, "id"):
                        continue
                    pid = parent.id
                    sc = _child_score(s)
                    if sc is None:
                        continue
                    if pid not in groups:
                        # (parent_program, child_scores, sampled_count)
                        groups[pid] = (parent, [sc], 0)
                    else:
                        groups[pid][1].append(sc)
                    # A parent may appear multiple times within one prompt-group due to n_samples_per_prompt.
                    # Only count one visit for that prompt-group.
                    if pid not in seen_parents_in_group:
                        seen_parents_in_group.add(pid)
                        groups[pid] = (groups[pid][0], groups[pid][1], int(groups[pid][2]) + 1)

        for pid, (parent, child_scores, sampled_count) in groups.items():
            try:
                parent_v = float((getattr(parent, "metrics", None) or {}).get("combined_score", 0.0))
            except Exception:
                parent_v = 0.0
            best_child = max(child_scores) if child_scores else None
            # Keep negative-score parents in DB, but skip gain accounting for them.
            # This avoids oversized delta_max jumps when a child moves from negative
            # error-like scores to large positive values.
            if parent_v <= 0.0:
                improvement = 0.0
            else:
                improvement = (best_child - parent_v) if (best_child is not None) else 0.0

            st = self._frontier_parent_state.get(pid) or {"visit_count": 0, "delta_max": 0.0, "stagnation_rounds": 0}
            # Visit accounting shared across potential ablations.
            # reset when this rollout strictly improves the best direct-child score.
            # Engineering convention: raw counts 0 and 1 both have no decay
            # after max(0, raw - 1). Reset to 1 so the next non-improving
            # expansion reaches 2 and starts decay, rather than waiting two rounds.
            if search_method == "zetaevolve_frontier":
                if best_child is not None:
                    path_eps = 1e-8
                    prev_best = st.get("best_direct_child_score", None)
                    if prev_best is None:
                        st["visit_count"] = 1
                        st["best_direct_child_score"] = float(best_child)
                    elif float(best_child) > float(prev_best) + path_eps:
                        st["visit_count"] = 1
                        st["best_direct_child_score"] = float(best_child)
                    else:
                        st["visit_count"] = int(st.get("visit_count", 0) or 0) + max(
                            0, int(sampled_count)
                        )
            else:
                # Count real parent usage from this rollout (works for random and frontier sampling).
                st["visit_count"] = int(st.get("visit_count", 0) or 0) + max(0, int(sampled_count))
            # delta_max: best observed single-step gain vs this parent when children arrive.
            # stagnation_rounds: tree-semantic only — set in _ensure_frontier_state_initialized when a program
            # first enters the DB frontier view (child vs parent's path_best). Do not bump here per rollout.
            if improvement > 0:
                st["delta_max"] = float(max(float(st.get("delta_max", 0.0) or 0.0), float(improvement)))
            self._frontier_parent_state[pid] = st

    def save_database(self, path: Optional[str] = None, iteration: int = 0) -> None:
        self.database.search_state = {
            "version": 1,
            "search_method": self.config.search_method,
            "initial_program_id": self._initial_program_id,
            "rollout_id": self._current_rollout_id,
            "frontier_parent_state": copy.deepcopy(self._frontier_parent_state),
            "random_state": random.getstate(),
        }
        self.database.save(path=path, iteration=iteration)
        self.database.last_iteration = iteration

    def restore_search_state(self) -> None:
        state = self.database.search_state
        if not isinstance(state, dict) or state.get("version") != 1:
            raise ValueError(
                "Snapshot lacks supported search state. Use a fresh save directory; "
                "exact resume is unavailable for this snapshot."
            )
        if state.get("search_method") != self.config.search_method:
            raise ValueError("Snapshot search method does not match the current configuration")

        def _as_tuple(value):
            return tuple(_as_tuple(item) for item in value) if isinstance(value, list) else value

        random_state = _as_tuple(state["random_state"])
        checked_rng = random.Random()
        checked_rng.setstate(random_state)
        frontier_state = copy.deepcopy(state["frontier_parent_state"])
        rollout_id = int(state["rollout_id"])
        self._frontier_parent_state = frontier_state
        self._initial_program_id = state["initial_program_id"]
        self._current_rollout_id = rollout_id
        random.setstate(random_state)

    # ---------------------------
    # Initialization paths (initial evaluation runs only once)
    # ---------------------------

    @timed_async_operation("Gym Initialize")
    async def initialize(self) -> None:
        """
        Async initialization: perform one-time evaluation of initial program and add to database.
        """
        if self._initialized:
            return

        logger.info("Evaluating initial program during initialization (async)")
        initial_metrics = await self._evaluate_initial_program_async()

        initial_program = Program(
            id=self._initial_program_id,
            code=self.initial_program_code,
            language=self.config.language,
            metrics=initial_metrics,
            parent_id=None,
            generation=0,
            iteration_found=0
        )
        self.database.add(initial_program, iteration=0)
        # Create initial snapshot for lazy penalty level 2
        self.database.init_old_code_hashes()
        print(
            f"[InitialProgram] Added to database with ID: {self._initial_program_id}, metrics: {initial_metrics}"
        )
        # assert False, "debug stop here"
        self._initialized = True

    def initialize_sync(self) -> None:
        """
        Synchronous initialization: one-time initial evaluation entry point for non-async environments.
        - If current thread already has a running loop, raises RuntimeError to avoid nested event loops.
        """
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            # No running event loop, safe to use asyncio.run
            asyncio.run(self.initialize())
        else:
            # When event loop already exists, synchronous wait causes nesting/deadlock, explicitly error
            raise RuntimeError(
                "initialize_sync() cannot be called when an event loop is running. "
                "Use `await gym.initialize()` instead."
            )

    async def _evaluate_initial_program_async(self) -> Dict:
        """Async helper for initial program evaluation"""
        try:
            # Evaluation timeout (seconds), default 1000
            timeout_s = getattr(self.config.evaluator, "timeout_s", None) or getattr(self.config.evaluator, "timeout", None) or 1000
            return await asyncio.wait_for(
                self.evaluator.evaluate_program(self.initial_program_code, self._initial_program_id),
                timeout=timeout_s
            )
        except asyncio.TimeoutError:
            logger.warning("Initial program evaluation timed out")
            return {}
        except Exception as e:
            logger.warning(f"Initial program evaluation failed: {e}")
            return {}

    # ---------------------------
    # Prompt recording/association (concurrency-safe)
    # ---------------------------

    async def _associate_prompt_with_program(self, program_id: str, parent_id: str, response: str):
        """Associate temporary prompt data with real program_id (concurrency-safe)"""
        if not self.log_prompts or self._program_prompts is None:
            return

        try:
            async with self._prompts_lock:
                matching_temp_keys = [
                    k for k in self._program_prompts.keys()
                    if k.startswith(f"temp_{parent_id}_")
                ]

                if matching_temp_keys:
                    temp_key = max(
                        matching_temp_keys,
                        key=lambda k: self._program_prompts[k]["timestamp"]
                    )
                    prompt_data = self._program_prompts[temp_key].copy()
                    prompt_data["llm_response"] = response
                    prompt_data["program_id"] = program_id
                    # Real program_id also records timestamp for easy cleanup
                    prompt_data.setdefault("timestamp", time.time())

                    self._program_prompts[program_id] = prompt_data
                    logger.debug(
                        f"Associated prompt data with program {program_id[:8]} from parent {parent_id[:8]}"
                    )
                else:
                    logger.debug(f"No prompt data found for parent {parent_id[:8]}")

                self._cleanup_prompt_cache_locked()

        except Exception as e:
            logger.warning(f"Failed to associate prompt with program {program_id[:8]}: {e}")

    async def _log_prompt_to_database(self, program_id: str, parent_id: str):
        """Persist prompt data to database checkpoint (concurrency-safe)"""
        if not self.log_prompts or self._program_prompts is None:
            return

        try:
            async with self._prompts_lock:
                prompt_data = self._program_prompts.get(program_id, {})
                if prompt_data and 'prompt' in prompt_data:
                    prompt = prompt_data['prompt']
                    response = prompt_data.get('llm_response', '')

                    database_prompt = {
                        'system': prompt.get('system', ''),
                        'user': prompt.get('user', ''),
                        'parent_id': parent_id,
                        'evolution_round': prompt_data.get('evolution_round', 0),
                        'island': prompt_data.get('island', 0),
                        'timestamp': prompt_data.get('timestamp', 0)
                    }

                    self.database.log_prompt(
                        program_id=program_id,
                        template_key='evolution_prompt',
                        prompt=database_prompt,
                        responses=[response] if response else []
                    )

                    logger.debug(f"Logged prompt to database for program {program_id[:8]}")
                else:
                    logger.debug(f"No prompt data to log for program {program_id[:8]}")

        except Exception as e:
            logger.warning(f"Failed to log prompt to database for {program_id[:8]}: {e}")

    def _cleanup_prompt_cache_locked(self):
        """
        Only call when self._prompts_lock is already held.
        - Clean up expired temporary keys
        - Trim by timestamp when total exceeds limit
        """
        if not self.log_prompts or self._program_prompts is None:
            return

        now = time.time()
        # 1) Clean up expired temporary keys
        old_temp_keys = [
            k for k, v in self._program_prompts.items()
            if k.startswith("temp_") and (now - v.get("timestamp", now)) > self._TEMP_PROMPT_TTL_SEC
        ]
        for k in old_temp_keys:
            self._program_prompts.pop(k, None)

        # 2) Total capacity trimming
        if len(self._program_prompts) > self._PROMPT_CACHE_MAX:
            # Sort by timestamp from old to new, delete first N items
            items = [
                (k, v.get("timestamp", 0.0)) for k, v in self._program_prompts.items()
            ]
            items.sort(key=lambda x: x[1])  # Oldest first
            to_delete = len(self._program_prompts) - self._PROMPT_CACHE_MAX
            for i in range(to_delete):
                self._program_prompts.pop(items[i][0], None)

            logger.debug(f"Trimmed prompt cache by {to_delete} items")

    def get_program_prompts(self, program_id: str) -> dict:
        """Get prompt debug data for a program (snapshot)"""
        if not self.log_prompts or self._program_prompts is None:
            return {}
        # No forced locking here, just read snapshot
        return self._program_prompts.get(program_id, {}).copy()

    # ---------------------------
    # Sampling/scoring (logic consistent with iteration.py)
    # ---------------------------


    # @timed_operation("Problem Generation")
    def problem_generator(self) -> Tuple[Dict[str, str], Program]:
        """
        Generate problem - reference iteration.py:52-92

        Returns:
            (prompt_dict, parent_program)
        """
        if self._frontier_parent_queue:
            pid = self._frontier_parent_queue.pop(0)
            parent = self.database.programs.get(pid) or self.database._sample_parent()
            inspirations = self.database._sample_inspirations(parent, n=self.config.prompt.num_inspiration_programs)
        else:
            parent, inspirations = self.database.sample(self.config.prompt.num_inspiration_programs)
        parent_artifacts = self.database.get_artifacts(parent.id)
        parent_island = parent.metadata.get("island", self.database.current_island)
        island_top_programs = self.database.get_top_programs(5, island_idx=parent_island)
        island_previous_programs = self.database.get_top_programs(3, island_idx=parent_island)

        def enhance_programs_with_artifacts(programs, include_artifacts):
            if not include_artifacts:
                return [p.to_dict() for p in programs]
            enhanced = []
            for p in programs:
                program_dict = p.to_dict()
                artifacts = self.database.get_artifacts(p.id)
                if artifacts:
                    program_dict['artifacts'] = artifacts
                enhanced.append(program_dict)
            return enhanced

        include_top_artifacts = (
            self.config.prompt.include_artifacts_for_all_programs
            or self.config.prompt.include_top_program_artifacts
        )
        include_inspiration_artifacts = (
            self.config.prompt.include_artifacts_for_all_programs
            or self.config.prompt.include_inspiration_artifacts
        )

        sm = getattr(self.config, "search_method", "") or ""
        append_user_suffix = ""
        prepend_user_prefix = ""
        parent_code_for_prompt = parent.code
        parent_metrics_for_prompt = parent.metrics
        if sm in ("zetaevolve_frontier", "puct_frontier"):
            # prompt_history_window L = how many ancestors to include above the selected parent.
            # L=0: no ancestral context. L=1: immediate parent. L=2: +grandparent.
            # L=3: +great-grandparent.
            # Short lineages: include only available ancestors; never invent placeholders that
            # pollute the prompt (except L>=1 at true root: one short note, once).
            try:
                hist_L = int(getattr(self.config, "prompt_history_window", 1))
            except Exception:
                hist_L = 1
            hist_L = max(0, min(hist_L, 8))

            ancestors = []
            cur = parent
            for _ in range(hist_L):
                pid = getattr(cur, "parent_id", None)
                if not pid:
                    break
                anc = self.database.programs.get(pid)
                if anc is None:
                    break
                ancestors.append(anc)
                cur = anc

            if hist_L == 0 or not ancestors:
                # No ancestral window content. Keep parent_program = selected parent.
                parent_code_for_prompt = parent.code
                parent_metrics_for_prompt = parent.metrics
                prepend_user_prefix = ""
                if hist_L >= 1 and not ancestors:
                    # Root / broken chain: brief note only (no fake code block).
                    prepend_user_prefix = (
                        "Ancestral context: none available yet "
                        "(root or lineage shorter than the history window). "
                        "Improve the current program directly.\n"
                    )
            else:
                # Diff-based ancestral window: only the selected parent appears as full
                # code (the "Current program" section). Each ancestor contributes one
                # unified diff (ancestor -> child) plus the score movement, newest step
                # first. This keeps L>=1 prompts compact instead of stacking N full
                # program listings.
                import difflib

                MAX_DIFF_CHARS = 2500   # per-step cap
                MAX_TOTAL_CHARS = 6000  # whole ancestral section cap

                parent_code_for_prompt = parent.code
                parent_metrics_for_prompt = parent.metrics

                def _score_str(prog):
                    s = (getattr(prog, "metrics", None) or {}).get("combined_score", None)
                    try:
                        return f"{float(s):.6f}" if s is not None else "N/A"
                    except Exception:
                        return "N/A"

                blocks = [
                    "Ancestral context (evolution steps, newest first; reference only)\n"
                    "Each step shows the code diff from an ancestor to its child and how "
                    "the score moved. The full code of the current program is below; use "
                    "these diffs to understand which changes helped or hurt.\n"
                ]
                total = 0
                # chain[i] evolved into chain[i-1]; chain[0] = selected parent
                chain = [parent] + ancestors
                for i in range(len(ancestors)):
                    child, anc = chain[i], chain[i + 1]
                    diff_lines = list(
                        difflib.unified_diff(
                            (anc.code or "").splitlines(),
                            (child.code or "").splitlines(),
                            fromfile=f"ancestor(depth={i + 1})",
                            tofile=("current_program" if i == 0 else f"ancestor(depth={i})"),
                            lineterm="",
                            n=3,
                        )
                    )
                    if diff_lines:
                        diff_text = "\n".join(diff_lines)
                        if len(diff_text) > MAX_DIFF_CHARS:
                            diff_text = (
                                diff_text[:MAX_DIFF_CHARS]
                                + "\n... [diff truncated] ..."
                            )
                        body = f"```diff\n{diff_text}\n```\n"
                    else:
                        body = "(no code change)\n"
                    block = (
                        f"---------------- Step -{i + 1}: "
                        f"ancestor(depth={i + 1}) -> "
                        f"{'current_program' if i == 0 else f'ancestor(depth={i})'} "
                        f"----------------\n"
                        f"combined_score: {_score_str(anc)} -> {_score_str(child)}\n"
                        + body
                    )
                    if total + len(block) > MAX_TOTAL_CHARS:
                        blocks.append(
                            "(older steps omitted: ancestral context budget reached)\n"
                        )
                        break
                    blocks.append(block)
                    total += len(block)
                prepend_user_prefix = "\n".join(blocks)

        try:
            _eval_timeout = (
                getattr(self.config.evaluator, "timeout_s", None)
                or getattr(self.config.evaluator, "timeout", None)
                or 360
            )
        except Exception:
            _eval_timeout = 360
        prompt = self.prompt_sampler.build_prompt(
            current_program=parent.code,
            parent_program=parent_code_for_prompt,
            program_metrics=parent_metrics_for_prompt,
            previous_programs=enhance_programs_with_artifacts(island_previous_programs, include_top_artifacts),
            top_programs=enhance_programs_with_artifacts(island_top_programs, include_top_artifacts),
            inspirations=enhance_programs_with_artifacts(inspirations, include_inspiration_artifacts),
            language=self.config.language,
            evolution_round=len(self.database.programs),
            diff_based_evolution=self.config.diff_based_evolution,
            program_artifacts=parent_artifacts if parent_artifacts else None,
            prepend_user_prefix=prepend_user_prefix,
            append_user_suffix=append_user_suffix,
            ada_eval_timeout=int(_eval_timeout),
        )

        # Store debug prompt (temporary key)
        if self.log_prompts and self._program_prompts is not None:
            prompt_data = {
                "parent_id": parent.id,
                "timestamp": time.time(),
                "prompt": prompt,
                "parent_program": parent.code,
                "parent_metrics": parent.metrics,
                "evolution_round": len(self.database.programs),
                "island": parent_island,
            }
            temp_key = f"temp_{parent.id}_{int(time.time() * 1000000)}"
            # Outside async context, avoid await; brief insert here, lock-free write risk is small (exclusive thread)
            self._program_prompts[temp_key] = prompt_data

            # Cleanup (lock-free fast path, real ordered cleanup happens when writing with lock)
            self._cleanup_prompt_cache_locked()

        return prompt, parent

    # @timed_async_operation("Response Scoring")
    async def response_scorer(
        self,
        response: str,
        parent_program: Program,
        sample_metadata: Optional[Dict[str, Any]] = None,
    ) -> Optional[Result]:
        """
        Score response with concurrency control - reference iteration.py:94-165

        Args:
            response: LLM response containing code modifications
            parent_program: Parent program object
            sample_metadata: Optional rollout Sample.metadata (e.g. evolving_gym_prompt_slot for per-slot top-k).

        Returns:
            Optional[Result] with evaluation results
        """
        async with self._evaluation_semaphore:
            result = Result()
            iteration_start = time.time()
            _slot_meta: Dict[str, Any] = {}
            if sample_metadata:
                _ps = sample_metadata.get("evolving_gym_prompt_slot")
                if _ps is not None:
                    _slot_meta["evolving_gym_prompt_slot"] = int(_ps)

            try:
                result.parent = parent_program

                # Parse response (diff / full-rewrite)
                logger.debug(f"Response length: {len(response)}")
                logger.debug(f"First 500 chars of response: {response[:500]}")

                if self.config.diff_based_evolution:
                    logger.debug("Using diff-based evolution")
                    diff_blocks = extract_diffs(response)
                    logger.debug(f"Extracted {len(diff_blocks) if diff_blocks else 0} diff blocks")

                    # Check for NO_DIFF_BLOCKS_ERROR (most severe)
                    if not diff_blocks:
                        logger.warning(ErrorMessages.get_message(ErrorCodes.NO_DIFF_BLOCKS_ERROR))
                        result.child_metrics = create_evaluation_metrics(
                            combined_score=ErrorCodes.NO_DIFF_BLOCKS_ERROR,
                            validity=0.0,
                            score_transform_config=self.score_transform_config
                        )
                        result.artifacts = {
                            "error": ErrorMessages.get_message(ErrorCodes.NO_DIFF_BLOCKS_ERROR),
                            "error_type": "no_diff_blocks"
                        }

                        # Create child program for error case
                        child_program = Program(
                            id=str(uuid.uuid4()),
                            code="",  # Empty code for no diff blocks case
                            language=self.config.language,
                            parent_id=parent_program.id,
                            generation=parent_program.generation + 1,
                            metrics=result.child_metrics,
                            iteration_found=self._current_rollout_id,
                            metadata={
                                "changes": ErrorMessages.get_message(ErrorCodes.NO_DIFF_BLOCKS_ERROR),
                                "parent_metrics": parent_program.metrics,
                                **_slot_meta,
                            }
                        )
                        result.child_program = child_program
                        return result

                    # Apply diffs
                    child_code = apply_diff(parent_program.code, response)
                    changes_summary = format_diff_summary(diff_blocks)
                    logger.info(f"Applied {len(diff_blocks)} diffs, resulting in {len(child_code)} chars")

                    # Check for NO_VALID_CHANGE (second most severe)
                    if check_code_identical(child_code, parent_program.code, self.config.language):
                        logger.warning(ErrorMessages.get_message(ErrorCodes.NO_VALID_CHANGE))
                        result.child_metrics = create_evaluation_metrics(
                            combined_score=ErrorCodes.NO_VALID_CHANGE,
                            validity=0.0,
                            score_transform_config=self.score_transform_config
                        )
                        result.artifacts = {
                            "error": ErrorMessages.get_message(ErrorCodes.NO_VALID_CHANGE),
                            "error_type": "no_valid_change"
                        }

                        child_program = Program(
                            id=str(uuid.uuid4()),
                            code=child_code,
                            language=self.config.language,
                            parent_id=parent_program.id,
                            generation=parent_program.generation + 1,
                            metrics=result.child_metrics,
                            iteration_found=self._current_rollout_id,
                            metadata={
                                "changes": ErrorMessages.get_message(ErrorCodes.NO_VALID_CHANGE),
                                "parent_metrics": parent_program.metrics,
                                **_slot_meta,
                            }
                        )
                        result.child_program = child_program
                        return result
                else:
                    assert False, "Full rewrite mode is not supported now!"

                # Length limit
                if len(child_code) > self.config.max_code_length:
                    logger.warning(
                        f"Generated code exceeds maximum length ({len(child_code)} > {self.config.max_code_length})"
                    )
                    print(f"[SingleTaskGym] Generated code exceeds maximum length ({len(child_code)} > {self.config.max_code_length})")
                    return None

                # Build child program object (before evaluation, for lazy detection)
                child_id = str(uuid.uuid4())
                child_program = Program(
                    id=child_id,
                    code=child_code,
                    language=self.config.language,
                    parent_id=parent_program.id,
                    generation=parent_program.generation + 1,
                    metrics={},  # Empty for now, lazy detection doesn't need evaluation metrics
                    iteration_found=self._current_rollout_id,
                    metadata={
                        "changes": changes_summary,
                        "parent_metrics": parent_program.metrics,
                        **_slot_meta,
                    },
                )

                # Additional lazy output detection (before evaluation to save computation)
                if self.lazy_output_penalty_level >= 2:
                    assert False, "Lazy output penalty level 2 is not supported in debug, comment this line to enable."
                    lazy_penalty = self.database.check_lazy_output(
                        child_program, parent_program, self.lazy_output_penalty_level
                    )

                    if lazy_penalty is not None:
                        # Lazy output, return penalty score directly without evaluation
                        result.child_metrics = {"combined_score": lazy_penalty}
                        result.child_program = child_program
                        result.child_program.metrics = result.child_metrics

                        logger.info(f"Lazy output penalty applied: {lazy_penalty}")
                        return result

                # Not lazy output, continue with normal evaluation
                timeout_s = getattr(self.config.evaluator, "timeout_s", None) or getattr(self.config.evaluator, "timeout", None) or 1000
                try:
                    result.child_metrics = await asyncio.wait_for(
                        self.evaluator.evaluate_program(child_code, child_id),
                        timeout=timeout_s
                    )
                except asyncio.TimeoutError:
                    logger.warning(f"Evaluation timed out for child {child_id[:8]}")
                    result.child_metrics = {
                        "combined_score": ErrorCodes.EXECUTION_ERROR,
                        "timeout": True,
                        "error": 0.0,
                        "validity": 0.0,
                    }
                    child_program.metrics = result.child_metrics
                    result.child_program = child_program
                    return result

                # Ensure combined_score exists (handle evaluator internal timeout/error cases)
                if "combined_score" not in result.child_metrics:
                    logger.warning(f"Missing combined_score in metrics for child {child_id[:8]}, using EXECUTION_ERROR")
                    result.child_metrics["combined_score"] = ErrorCodes.EXECUTION_ERROR
                if result.child_metrics.get("timeout") is True and "validity" not in result.child_metrics:
                    result.child_metrics["validity"] = 0.0

                # Artifacts
                artifacts = self.evaluator.get_pending_artifacts(child_id)

                # Update child program object with evaluation results
                child_program.metrics = result.child_metrics
                result.child_program = child_program

                # Associate/persist prompt (concurrency-safe)
                if self.log_prompts:
                    await self._associate_prompt_with_program(child_id, parent_program.id, response)
                    await self._log_prompt_to_database(child_id, parent_program.id)

                # Result fields
                result.llm_response = response
                result.artifacts = artifacts
                result.iteration_time = time.time() - iteration_start

                pending_envs = getattr(self.evaluator, "_pending_runtime_environments", None)
                if isinstance(pending_envs, dict) and child_id in pending_envs:
                    result.runtime_environment_path = pending_envs[child_id]

                logger.info(f"Successfully evaluated child program {child_id}, metrics: {result.child_metrics}")
                return result

            except asyncio.CancelledError:
                logger.info("response_scorer cancelled")
                raise
            except Exception as e:
                logger.exception(f"Error in gym iteration: {e}")
                print(f"[SingleTaskGym] Error in gym iteration: {e}")
                return None

    async def check_and_reinit_database(self, current_step: int = None, verbose: bool = True,
                                       add_historical_good_programs: int = 0) -> bool:
        """Check and execute database reinitialization"""

        async def reinit_func():
            # Reset initialization flag to allow reinitialization
            self._initialized = False
            await self.initialize()  # Load initial program

            # Load historical best programs
            print(f"add_historical_good_programs={add_historical_good_programs}")
            if add_historical_good_programs > 0:
                await self._reload_historical_programs(add_historical_good_programs, verbose)

        result = await self.database.database_reinit_async(
            initialize_func=reinit_func,
            initial_program_path=self.initial_program_path,
            current_step=current_step,
            verbose=verbose
        )

        # Only update step record after successful reinitialization
        if result and current_step is not None:
            self.database.last_reinit_step = current_step

        return result

    async def _reload_historical_programs(self, count: int, verbose: bool = True):
        """
        Reload historical best programs

        Args:
            count: Number of historical programs to load
            verbose: Whether to output detailed information
        """
        if not self.database.historical_best_programs:
            if verbose:
                print("[REINIT] No historical programs to reload")
            return

        # Sort by score and take top count
        sorted_historical = sorted(
            self.database.historical_best_programs,
            key=lambda x: x["score"],
            reverse=True
        )[:count]

        successful_reloads = 0

        for i, record in enumerate(sorted_historical):
            try:
                # Use saved metrics directly without re-evaluation
                historical_program = Program(
                    id=f"historical_{record['program_id'][:8]}_{i}",
                    code=record["code"],
                    language=record["language"],
                    metrics=record["metrics"],  # Use saved metrics directly
                    parent_id=None,
                    generation=0,
                    iteration_found=0
                )

                self.database.add(historical_program, iteration=0)
                successful_reloads += 1

                if verbose:
                    current_score = record["metrics"].get('combined_score', record["score"])
                    print(f"[REINIT] Reloaded historical program {i+1}/{count}: "
                          f"score={current_score:.6f}, ID={record['program_id'][:8]}")

            except Exception as e:
                if verbose:
                    print(f"[REINIT] Failed to reload historical program {i}: {e}")

        if verbose:
            print(f"[REINIT] Successfully reloaded {successful_reloads}/{len(sorted_historical)} historical programs")

    # === Recording and Visualization (Optional) ===

    def enable_recording(self, output_dir: Optional[str] = "./gym_output") -> None:
        """
        Enable recording and visualization functionality

        Args:
            output_dir: Output directory for recordings (defaults to gym_output)
        """
        from openevolve.evolving_gym.gym_recorder import GymRecorder
        self._recorder = GymRecorder(self, output_dir)
        logger.info("Recording enabled")

    def record_progress(self, training_step: int, **kwargs) -> None:
        """
        Record current gym state (requires initialize() + enable_recording() first)

        Args:
            training_step: Real training step number (required)
            **kwargs: Additional options passed to recorder (save_checkpoint, save_historical_records)
        """
        if self._recorder is None:
            logger.warning("Recording not enabled. Call enable_recording() first.")
            return

        self._recorder.record_step(training_step, **kwargs)

    @property
    def recording_enabled(self) -> bool:
        """Check if recording is enabled"""
        return self._recorder is not None
