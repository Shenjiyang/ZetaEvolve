# ===--------------------------------------------------------------------------------------===#
#
# This file implements the evaluator for the heilbronn problem for convex regions, with
# 13 points.
#
# ===--------------------------------------------------------------------------------------===#
#
# Some of the code in this file is adapted from:
#
# google-deepmind/alphaevolve_results:
# Licensed under the Apache License v2.0.
#
# ===--------------------------------------------------------------------------------------===#

import time
import numpy as np
import itertools
from scipy.spatial import ConvexHull
import os
import importlib.util
import hashlib

BENCHMARK = 0.030936889034895654
NUM_POINTS = 13


def _load_program_module(program_path: str):
    """
    Load candidate module from path with a unique module name.
    This prevents stale imports when basename is reused.
    """
    abs_program_path = os.path.abspath(program_path)
    unique_name = f"candidate_{hashlib.sha1((abs_program_path + str(time.time_ns())).encode()).hexdigest()}"
    spec = importlib.util.spec_from_file_location(unique_name, abs_program_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Failed to build import spec for {abs_program_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

# Scoring: min(triangle_area) / ConvexHull_area over all C(13,3) = 286 triangles.
# Decision space: 13 points in 2D = 26 continuous coordinate variables.
# No constraints on point coordinates; the evaluator scores any (13,2) array.
# Objective computed via differentiable operations (area = determinant formula).


def triangle_area(p1: np.ndarray, p2: np.ndarray, p3: np.ndarray) -> float:
    """Calculates the area of a triangle given its vertices p1, p2, and p3."""
    return abs(p1[0] * (p2[1] - p3[1]) + p2[0] * (p3[1] - p1[1]) + p3[0] * (p1[1] - p2[1])) / 2


def evaluate(program_path: str):
    try:
        program = _load_program_module(program_path)
        start_time = time.time()
        points = program.heilbronn_convex13()
        end_time = time.time()
        eval_time = end_time - start_time

        # validate
        if not isinstance(points, np.ndarray):
            points = np.array(points)

        if points.shape != (NUM_POINTS, 2):
            raise ValueError(f"Invalid shapes: points = {points.shape}, expected {(NUM_POINTS,2)}")
        # metrics
        min_triangle_area = min(
            [triangle_area(p1, p2, p3) for p1, p2, p3 in itertools.combinations(points, 3)]
        )
        convex_hull_area = ConvexHull(points).volume
        min_area_normalized = min_triangle_area / convex_hull_area

        return {
            "min_area_normalized": float(min_area_normalized),
            "combined_score": float(min_area_normalized / BENCHMARK),
            "eval_time": float(eval_time),
        }
    except Exception as e:
        return {"combined_score": 0.0, "error": str(e)}


if __name__ == "__main__":
    # Backwards-compat: bridges old evaluate() -> dict to the container JSON
    # protocol.  wrapper.py is copied from skydiscover/evaluation/wrapper.py.
    from wrapper import run

    run(evaluate)
