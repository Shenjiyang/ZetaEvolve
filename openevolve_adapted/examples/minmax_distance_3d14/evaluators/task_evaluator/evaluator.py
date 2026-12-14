# Evaluator: min-max distance ratio (3D, 14 points).
#
# Scoring: (dmin/dmax)^2, combined_score normalized by BENCHMARK.

import os
import time
import importlib.util
import hashlib

import numpy as np
import scipy as sp

NUM_POINTS = 14
DIMENSION = 3
BENCHMARK = 1 / 4.165849767  # benchmark for (dmin/dmax)^2


def _load_program_module(program_path: str):
    """
    Load candidate program from file path using a unique module key.
    Prevents stale module reuse across repeated evaluations.
    """
    abs_program_path = os.path.abspath(program_path)
    unique_name = f"candidate_{hashlib.sha1((abs_program_path + str(time.time_ns())).encode()).hexdigest()}"
    spec = importlib.util.spec_from_file_location(unique_name, abs_program_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Failed to build import spec for {abs_program_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def evaluate(program_path: str):
    try:
        program = _load_program_module(program_path)
        start_time = time.time()
        points = program.min_max_dist_dim3_14()
        end_time = time.time()
        eval_time = end_time - start_time

        if not isinstance(points, np.ndarray):
            points = np.array(points)

        if points.shape != (NUM_POINTS, DIMENSION):
            raise ValueError(
                f"Invalid shapes: points = {points.shape}, expected {(NUM_POINTS, DIMENSION)}"
            )

        pairwise_distances = sp.spatial.distance.pdist(points)
        min_distance = np.min(pairwise_distances)
        max_distance = np.max(pairwise_distances)

        ratio_sq = (min_distance / max_distance) ** 2 if max_distance > 0 else 0.0
        return {
            "min_max_ratio": float(ratio_sq),
            "combined_score": float(ratio_sq / BENCHMARK),
            "eval_time": float(eval_time),
        }
    except Exception as e:
        return {"combined_score": 0.0, "error": str(e)}


if __name__ == "__main__":
    from wrapper import run

    run(evaluate)

