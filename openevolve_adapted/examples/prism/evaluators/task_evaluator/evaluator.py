import importlib.util
import numpy as np
import time
import multiprocessing as mp
import traceback
from dataclasses import dataclass

GPU_MEM_SIZE = 80 # GB
MIN_INT = float('-inf')  # Define MIN_INT as negative infinity

@dataclass
class Model:
    model_name: str
    model_size: int
    req_rate: int
    slo: int
    cur_gpu_id: int


def _timeout_runner(q, func, args, kwargs):
    """Top-level target so spawn/fork both can pickle it (macOS-safe)."""
    try:
        q.put(("ok", func(*args, **kwargs)))
    except Exception as e:
        q.put(("err", repr(e)))


def run_with_timeout(func, args=(), kwargs=None, timeout_seconds=30):
    """
    Run a function with a hard timeout using a child process.
    Prefer fork when available (Linux / macOS) so dynamically loaded
    candidate functions do not need to be picklable under spawn.
    """
    if kwargs is None:
        kwargs = {}
    try:
        ctx = mp.get_context("fork")
    except ValueError:
        ctx = mp.get_context("spawn")
    q = ctx.Queue(maxsize=1)
    p = ctx.Process(target=_timeout_runner, args=(q, func, args, kwargs), daemon=True)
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
    """Convert a value to float safely"""
    try:
        if np.isnan(value) or np.isinf(value):
            return 0.0
        return float(value)
    except (TypeError, ValueError):
        return 0.0

def verify_gpu_mem_constraint(placement_data: dict[int, list[Model]]) -> bool:
    """
    Verify the whether models can fit into GPU memory
    """
    # Check if the placement data is valid
    if placement_data is None:
        return False

    # Check if the placement data is valid
    for gpu_id, models in placement_data.items():
        if sum(model.model_size for model in models) > GPU_MEM_SIZE:
            return False

    return True


def verify_complete_assignment(
    placement_data: dict[int, list[Model]], expected_models: list[Model], gpu_num: int
) -> tuple[bool, str]:
    """
    Ensure placement is structurally valid:
    - all gpu ids are in [0, gpu_num)
    - every expected model appears exactly once
    """
    if not isinstance(placement_data, dict):
        return False, "placement is not a dict"

    for gpu_id in placement_data.keys():
        if not isinstance(gpu_id, int) or gpu_id < 0 or gpu_id >= gpu_num:
            return False, f"invalid gpu_id: {gpu_id}"

    # NOTE:
    # This evaluator executes candidate code in a subprocess (run_with_timeout),
    # so object identity (id(model)) is not stable across process boundaries.
    # Use a serialization-stable key instead.
    expected_keys_list = [_model_key(m) for m in expected_models]
    expected_keys = set(expected_keys_list)
    if len(expected_keys) != len(expected_keys_list):
        return False, "non-unique expected model keys"
    assigned_keys = []
    for models in placement_data.values():
        if not isinstance(models, list):
            return False, "placement[gpu_id] is not a list"
        for model in models:
            if not isinstance(model, Model):
                return False, "placement contains non-Model value"
            assigned_keys.append(_model_key(model))

    assigned_key_set = set(assigned_keys)
    if len(assigned_keys) != len(assigned_key_set):
        return False, "duplicate model assignment detected"
    if assigned_key_set != expected_keys:
        missing = len(expected_keys - assigned_key_set)
        extra = len(assigned_key_set - expected_keys)
        return False, f"incomplete assignment: missing={missing}, extra={extra}"
    return True, ""


def _model_key(model: Model) -> str:
    """
    Return a process-stable model key for assignment validation and lookup.
    Prefer explicit uid (attached before subprocess execution); fallback to name.
    """
    uid = getattr(model, "_oe_uid", None)
    if uid is not None:
        return str(uid)
    # Fallback key when uid is unavailable (e.g., legacy paths).
    # Include multiple stable fields to reduce collision risk.
    return f"name={model.model_name}|size={model.model_size}|rate={model.req_rate}|slo={model.slo}|cur={model.cur_gpu_id}"


def calculate_kvcache_pressure(placement_data: dict[int, list[Model]]) -> float:
    """
    Calculate the KVCache pressure
    """
    max_kvpr = MIN_INT
    for gpu_id, models in placement_data.items():
        total_model_size = sum(model.model_size for model in models)
        total_weighted_req_rate = sum(model.req_rate / model.slo for model in models)
        if GPU_MEM_SIZE - total_model_size > 0:
            kvpr = total_weighted_req_rate / (GPU_MEM_SIZE - total_model_size)
        else:
            kvpr = 1000000
        max_kvpr = max(max_kvpr, kvpr)

    return max_kvpr


def generate_test_gpu_models(num_tests=50):
    """
    Generate multiple test signals with different characteristics
    """
    test_cases = []
    np.random.seed(42)

    for i in range(num_tests):
        gpu_num = np.random.randint(5, 10)
        gpu_models = []
        for j in range(gpu_num*2):
            model_size = np.random.randint(10, 30)
            req_rate = np.random.randint(1, 10)
            slo = np.random.randint(5, 10)
            gpu_models.append(Model(model_name=f"model_{j}", model_size=model_size, req_rate=req_rate, slo=slo, cur_gpu_id=j))

        test_cases.append((gpu_num, gpu_models))

    return test_cases

def evaluate(program_path):
    """
    Main evaluation function that tests the signal processing algorithm
    on multiple test signals and calculates the composite performance metric.
    """
    try:
        # Load the program
        spec = importlib.util.spec_from_file_location("program", program_path)
        program = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(program)

        # Check if required function exists
        if not hasattr(program, "compute_model_placement"):
            return {
                "max_kvpr": 0.0,
                "success_rate": 0.0,
                "combined_score": 0.0,
                "error": "Missing compute_model_placement function",
                }

        # Generate test gpu and models
        test_gpu_models = generate_test_gpu_models()

        # Collect metrics across all tests
        all_kvpr = []
        all_metrics = []
        successful_runs = 0

        for i, (gpu_num, gpu_models) in enumerate(test_gpu_models):
            try:
                # Attach stable keys before subprocess execution so returned objects can
                # be matched against originals without relying on process-local id().
                for idx, m in enumerate(gpu_models):
                    setattr(m, "_oe_uid", f"m{idx}")

                # Snapshot original model attributes BEFORE candidate runs.
                # Candidates receive live Model objects and could mutate fields (e.g. req_rate)
                # to artificially lower KVCache pressure. We always score against the original
                # attributes to prevent this exploit.
                orig = {
                    _model_key(m): {
                        "model_size": float(m.model_size),
                        "req_rate": float(m.req_rate),
                        "slo": float(m.slo),
                    }
                    for m in gpu_models
                }

                # Run the algorithm with timeout
                start_time = time.time()

                # Call the program's main function
                result = run_with_timeout(
                    program.compute_model_placement,
                    kwargs={
                        'gpu_num': gpu_num,
                        'models': gpu_models
                    },
                    timeout_seconds=10
                )

                execution_time = time.time() - start_time

                # Validate result format
                if not isinstance(result, dict):
                    print(f"Placement {i}: Invalid result format")
                    continue

                ok_assignment, msg = verify_complete_assignment(result, gpu_models, gpu_num)
                if not ok_assignment:
                    print(f"Placement {i}: Invalid assignment - {msg}")
                    continue
                if not verify_gpu_mem_constraint(result):
                    print(f"Placement {i}: GPU memory constraint violated")
                    continue

                # Calculate metrics using the generated test signal
                # Score KVCache pressure using ORIGINAL (pre-candidate) model attributes.
                max_kvpr = MIN_INT
                for gpu_id, models in result.items():
                    total_model_size = 0.0
                    total_weighted_req_rate = 0.0
                    for model in models:
                        o = orig.get(_model_key(model))
                        if o is None:
                            # Should not happen if assignment validation passed.
                            raise ValueError("unknown model key in placement")
                        total_model_size += o["model_size"]
                        total_weighted_req_rate += o["req_rate"] / o["slo"]
                    if GPU_MEM_SIZE - total_model_size > 0:
                        kvpr = total_weighted_req_rate / (GPU_MEM_SIZE - total_model_size)
                    else:
                        kvpr = 1000000
                    max_kvpr = max(max_kvpr, kvpr)

                # Store metrics
                metrics = {
                    'max_kvpr': safe_float(max_kvpr),
                    'execution_time': safe_float(execution_time),
                }

                all_kvpr.append(safe_float(max_kvpr))
                all_metrics.append(metrics)
                successful_runs += 1

            except TimeoutError:
                print(f"Placement {i}: Timeout")
                continue
            except Exception as e:
                print(f"Placement {i}: Error - {str(e)}")
                continue

        # If no successful runs, return minimal scores
        if successful_runs == 0:
            return {
                    "max_kvpr": 0.0,
                    "success_rate": 0.0,
                    "combined_score": 0.0,
                    "error": "All test signals failed"
                }

        print(all_metrics)
        # Calculate aggregate metrics
        avg_kvpr = np.mean(all_kvpr)
        if avg_kvpr != 0:
            avg_kvpr = 1.0 / avg_kvpr
        avg_execution_time = np.mean([m['execution_time'] for m in all_metrics])
        success_rate = successful_runs / len(test_gpu_models)

        return {
                "max_kvpr": safe_float(avg_kvpr),
                "execution_time": safe_float(avg_execution_time),
                "success_rate": safe_float(success_rate),
                "combined_score": safe_float(avg_kvpr) + safe_float(success_rate),
            }

    except Exception as e:
        print(f"Evaluation failed: {str(e)}")
        print(traceback.format_exc())
        return {
                "max_kvpr": 0.0,
                "success_rate": 0.0,
                "combined_score": 0.0,
                "error": str(e)
            }


if __name__ == "__main__":
    # Backwards-compat: bridges old evaluate() -> dict to the container JSON
    # protocol.  wrapper.py is auto-injected at build time from
    # skydiscover/evaluation/wrapper.py.
    from wrapper import run

    run(evaluate)
