"""
Evaluator for the Real-Time Adaptive Signal Processing Algorithm (ZetaEvolve).

Scoring matches SkyDiscover ``benchmarks/math/signal_processing/evaluator/evaluator.py``:
same metrics, weights, ``generate_test_signals``, timeouts, and **no post-hoc cropping**
of ``filtered_signal`` (wrong-length outputs fail that testcase like upstream).

Zeta-only: optional ``process_signal`` fallback if ``run_signal_processing`` is absent.
Per-call timeout uses a child process (Sky uses a thread pool); numerical results are the same.
"""

from __future__ import annotations

import importlib.util
import multiprocessing as mp
import time

import numpy as np
from scipy.stats import pearsonr


def run_with_timeout(func, args=(), kwargs=None, timeout_seconds: int = 10):
    """Run *func* in a child process; default timeout matches Sky evaluate()."""
    if kwargs is None:
        kwargs = {}
    q: mp.Queue = mp.Queue(maxsize=1)

    def _runner():
        try:
            q.put(("ok", func(*args, **kwargs)))
        except Exception as e:
            q.put(("err", repr(e)))

    p = mp.Process(target=_runner, daemon=True)
    p.start()
    p.join(timeout_seconds)
    if p.is_alive():
        p.terminate()
        p.join()
        raise TimeoutError(f"Function timed out after {timeout_seconds} seconds")
    if q.empty():
        raise RuntimeError("Function exited without returning a result")
    status, payload = q.get()
    if status == "err":
        raise RuntimeError(payload)
    return payload


def safe_float(value):
    try:
        if np.isnan(value) or np.isinf(value):
            return 0.0
        return float(value)
    except (TypeError, ValueError):
        return 0.0


def calculate_slope_changes(signal_data):
    if len(signal_data) < 3:
        return 0
    diffs = np.diff(signal_data)
    sign_changes = 0
    for i in range(1, len(diffs)):
        if np.sign(diffs[i]) != np.sign(diffs[i - 1]) and diffs[i - 1] != 0:
            sign_changes += 1
    return sign_changes


def calculate_lag_error(filtered_signal, original_signal, window_size):
    if len(filtered_signal) == 0:
        return 1.0
    delay = window_size - 1
    if len(original_signal) <= delay:
        return 1.0
    recent_filtered = filtered_signal[-1]
    recent_original = original_signal[delay + len(filtered_signal) - 1]
    return abs(recent_filtered - recent_original)


def calculate_average_tracking_error(filtered_signal, original_signal, window_size):
    if len(filtered_signal) == 0:
        return 1.0
    delay = window_size - 1
    if len(original_signal) <= delay:
        return 1.0
    aligned_original = original_signal[delay : delay + len(filtered_signal)]
    min_length = min(len(filtered_signal), len(aligned_original))
    if min_length == 0:
        return 1.0
    filtered_aligned = filtered_signal[:min_length]
    original_aligned = aligned_original[:min_length]
    return float(np.mean(np.abs(filtered_aligned - original_aligned)))


def calculate_false_reversal_penalty(filtered_signal, clean_signal, window_size):
    if len(filtered_signal) < 3 or len(clean_signal) < 3:
        return 0
    delay = window_size - 1
    if len(clean_signal) <= delay:
        return 1.0
    aligned_clean = clean_signal[delay : delay + len(filtered_signal)]
    min_length = min(len(filtered_signal), len(aligned_clean))
    if min_length < 3:
        return 0
    filtered_aligned = filtered_signal[:min_length]
    clean_aligned = aligned_clean[:min_length]
    filtered_diffs = np.diff(filtered_aligned)
    clean_diffs = np.diff(clean_aligned)
    false_reversals = 0
    for i in range(1, len(filtered_diffs)):
        filtered_change = (
            np.sign(filtered_diffs[i]) != np.sign(filtered_diffs[i - 1]) and filtered_diffs[i - 1] != 0
        )
        clean_change = np.sign(clean_diffs[i]) != np.sign(clean_diffs[i - 1]) and clean_diffs[i - 1] != 0
        if filtered_change and not clean_change:
            false_reversals += 1
    return false_reversals


def calculate_composite_score(S, L_recent, L_avg, R, alpha=(0.3, 0.2, 0.2, 0.3)):
    S_norm = min(S / 50.0, 2.0)
    L_recent_norm = min(L_recent, 2.0)
    L_avg_norm = min(L_avg, 2.0)
    R_norm = min(R / 25.0, 2.0)
    penalty = alpha[0] * S_norm + alpha[1] * L_recent_norm + alpha[2] * L_avg_norm + alpha[3] * R_norm
    return float(1.0 / (1.0 + penalty))


def generate_test_signals(num_signals=5):
    test_signals = []
    for i in range(num_signals):
        np.random.seed(42 + i)
        length = 500 + i * 100
        noise_level = 0.2 + i * 0.1
        t = np.linspace(0, 10, length)
        if i == 0:
            clean = 2 * np.sin(2 * np.pi * 0.5 * t) + 0.1 * t
        elif i == 1:
            clean = (
                np.sin(2 * np.pi * 0.5 * t)
                + 0.5 * np.sin(2 * np.pi * 2 * t)
                + 0.2 * np.sin(2 * np.pi * 5 * t)
            )
        elif i == 2:
            clean = np.sin(2 * np.pi * (0.5 + 0.2 * t) * t)
        elif i == 3:
            clean = np.concatenate(
                [
                    np.ones(length // 3),
                    2 * np.ones(length // 3),
                    0.5 * np.ones(length - 2 * (length // 3)),
                ]
            )
        else:
            clean = np.cumsum(np.random.randn(length) * 0.1) + 0.05 * t
        noise = np.random.normal(0, noise_level, length)
        noisy = clean + noise
        test_signals.append((noisy, clean))
    return test_signals


def _load_program(program_path: str):
    spec = importlib.util.spec_from_file_location("candidate", program_path)
    if spec is None or spec.loader is None:
        raise RuntimeError("Failed to load candidate module spec")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _invoke_candidate(module, noisy_signal: np.ndarray, window_size: int):
    """
    Sky path first, then Zeta ``process_signal`` path. Returns raw filtered array or raises.
    """
    if hasattr(module, "run_signal_processing"):
        result = run_with_timeout(
            module.run_signal_processing,
            kwargs={"noisy_signal": noisy_signal, "window_size": window_size},
            timeout_seconds=10,
        )
        if not isinstance(result, dict) or "filtered_signal" not in result:
            raise ValueError("run_signal_processing must return dict with filtered_signal")
        return np.asarray(result["filtered_signal"], dtype=float)

    if hasattr(module, "process_signal"):
        return np.asarray(
            run_with_timeout(
                module.process_signal,
                args=(noisy_signal,),
                kwargs={"window_size": window_size},
                timeout_seconds=10,
            ),
            dtype=float,
        )

    raise AttributeError("Candidate must define run_signal_processing or process_signal")


def evaluate(program_path: str) -> dict:
    start = time.time()
    program = _load_program(program_path)
    test_signals = generate_test_signals(5)
    all_scores: list[float] = []
    all_metrics: list[dict] = []
    successful_runs = 0
    window_size = 20

    for i, (noisy_signal, clean_signal) in enumerate(test_signals):
        try:
            t0 = time.time()
            raw_filtered = _invoke_candidate(program, noisy_signal, window_size)
            execution_time = time.time() - t0

            # SkyDiscover: use candidate output as-is (only convert + empty check).
            filtered_signal = np.asarray(raw_filtered, dtype=float)
            if filtered_signal.size == 0:
                continue

            S = calculate_slope_changes(filtered_signal)
            L_recent = calculate_lag_error(filtered_signal, noisy_signal, window_size)
            L_avg = calculate_average_tracking_error(filtered_signal, noisy_signal, window_size)
            R = calculate_false_reversal_penalty(filtered_signal, clean_signal, window_size)
            composite_score = calculate_composite_score(S, L_recent, L_avg, R)

            correlation = 0.0
            noise_reduction = 0.0
            try:
                delay = window_size - 1
                aligned_clean = clean_signal[delay : delay + len(filtered_signal)]
                min_length = min(len(filtered_signal), len(aligned_clean))
                if min_length > 1:
                    corr_val = pearsonr(filtered_signal[:min_length], aligned_clean[:min_length])[0]
                    correlation = float(corr_val) if not np.isnan(corr_val) else 0.0
                aligned_noisy = noisy_signal[delay : delay + len(filtered_signal)]
                aligned_noisy = aligned_noisy[:min_length]
                aligned_clean = aligned_clean[:min_length]
                if min_length > 0:
                    noise_before = np.var(aligned_noisy - aligned_clean)
                    noise_after = np.var(filtered_signal[:min_length] - aligned_clean)
                    noise_reduction = (noise_before - noise_after) / noise_before if noise_before > 0 else 0.0
                    noise_reduction = max(0.0, float(noise_reduction))
            except Exception:
                pass

            metrics = {
                "slope_changes": safe_float(S),
                "lag_error": safe_float(L_recent),
                "avg_error": safe_float(L_avg),
                "false_reversals": safe_float(R),
                "composite_score": safe_float(composite_score),
                "correlation": safe_float(correlation),
                "noise_reduction": safe_float(noise_reduction),
                "execution_time": safe_float(execution_time),
                "signal_length": len(filtered_signal),
            }
            all_scores.append(float(composite_score))
            all_metrics.append(metrics)
            successful_runs += 1
        except TimeoutError:
            continue
        except Exception:
            continue

    if successful_runs == 0:
        elapsed = time.time() - start
        return {
            "combined_score": 0.0,
            "composite_score": 0.0,
            "overall_score": 0.0,
            "slope_changes": 100.0,
            "lag_error": 1.0,
            "avg_error": 1.0,
            "false_reversals": 50.0,
            "correlation": 0.0,
            "noise_reduction": 0.0,
            "success_rate": 0.0,
            "smoothness_score": 0.0,
            "responsiveness_score": 0.0,
            "accuracy_score": 0.0,
            "efficiency_score": 0.0,
            "eval_time": float(elapsed),
            "error": "All test signals failed",
        }

    avg_composite_score = float(np.mean(all_scores))
    avg_slope_changes = float(np.mean([m["slope_changes"] for m in all_metrics]))
    avg_lag_error = float(np.mean([m["lag_error"] for m in all_metrics]))
    avg_avg_error = float(np.mean([m["avg_error"] for m in all_metrics]))
    avg_false_reversals = float(np.mean([m["false_reversals"] for m in all_metrics]))
    avg_correlation = float(np.mean([m["correlation"] for m in all_metrics]))
    avg_noise_reduction = float(np.mean([m["noise_reduction"] for m in all_metrics]))
    avg_execution_time = float(np.mean([m["execution_time"] for m in all_metrics]))
    success_rate = successful_runs / len(test_signals)

    smoothness_score = 1.0 / (1.0 + avg_slope_changes / 20.0)
    responsiveness_score = 1.0 / (1.0 + avg_lag_error)
    accuracy_score = max(0.0, avg_correlation)
    efficiency_score = min(1.0, 1.0 / max(0.001, avg_execution_time))
    overall_score = (
        0.4 * avg_composite_score
        + 0.2 * smoothness_score
        + 0.2 * accuracy_score
        + 0.1 * avg_noise_reduction
        + 0.1 * success_rate
    )
    if accuracy_score < 0.1:
        overall_score = 0.0

    elapsed = time.time() - start
    # Sky primary keys + Zeta avg_* aliases (same values) for downstream logs
    return {
        "combined_score": safe_float(overall_score),
        "composite_score": safe_float(avg_composite_score),
        "overall_score": safe_float(overall_score),
        "avg_score": safe_float(avg_composite_score),
        "slope_changes": safe_float(avg_slope_changes),
        "lag_error": safe_float(avg_lag_error),
        "avg_error": safe_float(avg_avg_error),
        "false_reversals": safe_float(avg_false_reversals),
        "correlation": safe_float(avg_correlation),
        "noise_reduction": safe_float(avg_noise_reduction),
        "avg_slope_changes": safe_float(avg_slope_changes),
        "avg_lag_error": safe_float(avg_lag_error),
        "avg_tracking_error": safe_float(avg_avg_error),
        "avg_false_reversals": safe_float(avg_false_reversals),
        "avg_correlation": safe_float(avg_correlation),
        "avg_noise_reduction": safe_float(avg_noise_reduction),
        "smoothness_score": safe_float(smoothness_score),
        "responsiveness_score": safe_float(responsiveness_score),
        "accuracy_score": safe_float(accuracy_score),
        "efficiency_score": safe_float(efficiency_score),
        "execution_time": safe_float(avg_execution_time),
        "success_rate": safe_float(success_rate),
        "eval_time": float(elapsed),
    }


if __name__ == "__main__":
    from wrapper import run

    run(evaluate)
