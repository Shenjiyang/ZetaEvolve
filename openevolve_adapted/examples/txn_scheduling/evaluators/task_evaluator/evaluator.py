import importlib.util
import os
import pickle
import signal
import subprocess
import sys
import tempfile
import time
import traceback

import numpy as np
from txn_simulator import Workload
from workloads import WORKLOAD_1, WORKLOAD_2, WORKLOAD_3

# Keep evaluator self-contained: it runs inside a per-task venv without openevolve on PYTHONPATH.
# Match ZetaEvolve error_constants.ErrorCodes.VALIDATION_FAILED.
VALIDATION_FAILED_SCORE = -0.1


class TimeoutError(Exception):
    pass


def _get_eval_memory_limit_bytes() -> int:
    """
    Per-evaluation subprocess memory cap.
    Override with TXN_EVAL_MAX_MEMORY_GB (default: 16).
    """
    raw = os.environ.get("TXN_EVAL_MAX_MEMORY_GB", "16").strip()
    try:
        gb = float(raw)
    except Exception:
        gb = 16.0
    gb = max(1.0, gb)
    return int(gb * 1024 * 1024 * 1024)


def _limit_subprocess_memory_unix(max_bytes: int):
    """
    Return preexec_fn that sets RLIMIT_AS/RLIMIT_DATA for child process.
    Linux-only; ignored on non-posix platforms.
    """
    def _setter():
        try:
            import resource
            resource.setrlimit(resource.RLIMIT_AS, (max_bytes, max_bytes))
            try:
                resource.setrlimit(resource.RLIMIT_DATA, (max_bytes, max_bytes))
            except Exception:
                pass
        except Exception:
            # If limit setup fails, do not crash evaluator startup.
            pass
    return _setter


def timeout_handler(signum, frame):
    """Handle timeout signal"""
    raise TimeoutError("Function execution timed out")


def validate_schedule(txn_seq, *, num_txns: int) -> bool:
    """
    A valid schedule must be a permutation of [0..num_txns-1].

    NOTE: the original implementation validated only against len(txn_seq), which
    incorrectly treated [] as valid and allowed many invalid sequences.
    """
    if not isinstance(txn_seq, (list, tuple)):
        return False
    if len(txn_seq) != int(num_txns):
        return False
    try:
        s = set(int(x) for x in txn_seq)
    except Exception:
        return False
    return s == set(range(int(num_txns)))


def _evaluate_three_workloads(schedule_list) -> tuple[bool, float, int, str]:
    """
    Recompute makespan from returned schedules and validate them.
    Returns (valid, makespan_sum, n_schedules, error_msg).
    """
    if not isinstance(schedule_list, (list, tuple)) or len(schedule_list) != 3:
        return False, 0.0, 0, "schedule must be a list of 3 sequences (one per workload)"

    workloads = [Workload(WORKLOAD_1), Workload(WORKLOAD_2), Workload(WORKLOAD_3)]
    total = 0.0
    for wl, seq in zip(workloads, schedule_list):
        if not validate_schedule(seq, num_txns=wl.num_txns):
            return False, 0.0, len(schedule_list), f"invalid schedule permutation (expected 0..{wl.num_txns-1})"
        # Recompute true makespan/cost for this workload.
        total += float(wl.get_opt_seq_cost(list(seq)))
    return True, float(total), len(schedule_list), ""


def run_with_timeout(program_path, timeout_seconds=20):
    """
    Run the program in a separate process with timeout
    using a simple subprocess approach

    Args:
        program_path: Path to the program file
        timeout_seconds: Maximum execution time in seconds

    Returns:
        makespan, schedule tuple from the program
    """
    # Create a temporary file to execute
    # Ensure the scheduling module directory is on sys.path for imports like `import workloads`
    sched_dir = os.path.dirname(os.path.abspath(__file__))
    with tempfile.NamedTemporaryFile(suffix=".py", delete=False) as temp_file:
        # Write a script that executes the program and saves results
        script = f"""
import sys
import numpy as np
import os
import pickle
import traceback

# Add the directory to sys.path
sys.path.insert(0, os.path.dirname('{program_path}'))
# Also add the scheduling directory for importing sibling modules like `workloads`
sys.path.insert(0, r'{sched_dir}')

# Debugging info
print(f"Running in subprocess, Python version: {{sys.version}}")
print(f"Program path: {program_path}")

try:
    # Import the program
    spec = __import__('importlib.util').util.spec_from_file_location("program", '{program_path}')
    program = __import__('importlib.util').util.module_from_spec(spec)
    spec.loader.exec_module(program)
    
    # Run the packing function
    print("Calling scheduling()...")
    makespan, schedule = program.get_random_costs()
    print(f"scheduling() returned successfully: makespan = {{makespan}}")

    # Save results to a file
    results = {{
        'makespan': makespan,
        'schedule': schedule,
    }}

    with open('{temp_file.name}.results', 'wb') as f:
        pickle.dump(results, f)
    print(f"Results saved to {temp_file.name}.results")
    
except Exception as e:
    # If an error occurs, save the error instead
    print(f"Error in subprocess: {{str(e)}}")
    traceback.print_exc()
    with open('{temp_file.name}.results', 'wb') as f:
        pickle.dump({{'error': str(e)}}, f)
    print(f"Error saved to {temp_file.name}.results")
"""
        temp_file.write(script.encode())
        temp_file_path = temp_file.name

    results_path = f"{temp_file_path}.results"

    try:
        # Run the script with timeout
        popen_kwargs = {
            "args": [sys.executable, temp_file_path],
            "stdout": subprocess.PIPE,
            "stderr": subprocess.PIPE,
        }
        # Prevent bad samples from exhausting host memory.
        if os.name == "posix":
            popen_kwargs["preexec_fn"] = _limit_subprocess_memory_unix(
                _get_eval_memory_limit_bytes()
            )

        process = subprocess.Popen(**popen_kwargs)

        try:
            stdout, stderr = process.communicate(timeout=timeout_seconds)
            exit_code = process.returncode

            # Always print output for debugging purposes
            print(f"Subprocess stdout: {stdout.decode()}")
            if stderr:
                print(f"Subprocess stderr: {stderr.decode()}")

            # Still raise an error for non-zero exit codes, but only after printing the output
            if exit_code != 0:
                raise RuntimeError(f"Process exited with code {exit_code}")

            # Load the results
            if os.path.exists(results_path):
                with open(results_path, "rb") as f:
                    results = pickle.load(f)

                # Check if an error was returned
                if "error" in results:
                    raise RuntimeError(f"Program execution failed: {results['error']}")

                return results["makespan"], results["schedule"]
            else:
                raise RuntimeError("Results file not found")

        except subprocess.TimeoutExpired:
            # Kill the process if it times out
            process.kill()
            process.wait()
            raise TimeoutError(f"Process timed out after {timeout_seconds} seconds")

    finally:
        # Clean up temporary files
        if os.path.exists(temp_file_path):
            os.unlink(temp_file_path)
        if os.path.exists(results_path):
            os.unlink(results_path)


def evaluate(program_path):
    """
    Evaluate the program by running it once and checking the schedule

    Args:
        program_path: Path to the program file

    Returns:
        Dictionary of metrics
    """

    try:
        # For constructor-based approaches, a single evaluation is sufficient
        # since the result is deterministic
        start_time = time.time()

        # Use subprocess to run with timeout.
        # Program returns (makespan, [schedule1, schedule2, schedule3]) but we do NOT trust makespan:
        # we recompute makespan from returned schedules to prevent invalid schedules from inflating score.
        _reported_makespan, schedule = run_with_timeout(program_path, timeout_seconds=600)

        end_time = time.time()
        eval_time = end_time - start_time

        valid, makespan, n_sched, vmsg = _evaluate_three_workloads(schedule)

        # Validity score
        validity = 1.0 if valid else 0.0

        # Combined score - higher is better, positive values that scale with makespan
        # Use reciprocal scaling: higher makespan = lower score, but always positive
        if not valid:
            combined_score = float(VALIDATION_FAILED_SCORE)
        else:
            combined_score = 1000 / (1 + makespan) * 1000

        print(f"Evaluation: valid={valid}, makespan={makespan}, time={eval_time:.2f}s")

        return {
            "makespan": float(makespan),
            "schedule": float(n_sched),
            "validity": float(validity),
            "combined_score": float(combined_score),
            "validation_msg": vmsg if vmsg else "",
        }

    except Exception as e:
        print(f"Evaluation failed completely: {str(e)}")
        traceback.print_exc()
        return {
            "makespan": 0.0,
            "schedule": 0.0,
            "validity": 0.0,
            "combined_score": 0.0,
        }

# Stage-based evaluation for cascade evaluation
def evaluate_stage1(program_path):
    """
    First stage evaluation - quick validation check
    """
    try:
        # Use the simplified subprocess approach
        try:
            _reported_makespan, schedule = run_with_timeout(program_path, timeout_seconds=600)
            valid, makespan, n_sched, vmsg = _evaluate_three_workloads(schedule)

            # Simple combined score for stage 1 - positive values that scale with makespan
            combined_score = (1000 / (1 + makespan) * 1000) if valid else float(VALIDATION_FAILED_SCORE)

            # Return evaluation metrics
            return {
                "validity": 1.0 if valid else 0.0,
                "makespan": float(makespan),
                "schedule": float(n_sched),
                "combined_score": float(combined_score),
                "validation_msg": vmsg if vmsg else "",
            }

        except TimeoutError as e:
            print(f"Stage 1 evaluation timed out: {e}")
            return {"validity": 0.0, "combined_score": 0.0, "error": "Timeout"}
        except Exception as e:
            print(f"Stage 1 evaluation failed: {e}")
            print(traceback.format_exc())
            return {"validity": 0.0, "combined_score": 0.0, "error": str(e)}

    except Exception as e:
        print(f"Stage 1 evaluation failed completely: {e}")
        print(traceback.format_exc())
        return {"validity": 0.0, "combined_score": 0.0, "error": str(e)}


def evaluate_stage2(program_path):
    """
    Second stage evaluation - full evaluation
    """
    # Full evaluation as in the main evaluate function
    return evaluate(program_path)


if __name__ == "__main__":
    # Backwards-compat: bridges old evaluate() -> dict to the container JSON
    # protocol.  wrapper.py is auto-injected at build time from
    # skydiscover/evaluation/wrapper.py.
    from wrapper import run

    run(evaluate)
