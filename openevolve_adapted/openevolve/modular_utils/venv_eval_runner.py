import hashlib
import os
import subprocess
import sys
import threading
from pathlib import Path
from typing import Optional, Tuple

# Thread-local sandbox cwd for parallel evals: subprocess.run(cwd=...) avoids process-global os.chdir + lock.
_sandbox_cwd_local = threading.local()
_DEFAULT_PIP_INDEX_URL = "https://pypi.tuna.tsinghua.edu.cn/simple"


def push_eval_sandbox_cwd(path: str) -> None:
    """Set isolated working directory for the current worker thread (venv evaluator subprocess)."""
    _sandbox_cwd_local.path = os.path.abspath(path)


def pop_eval_sandbox_cwd() -> None:
    """Clear thread-local sandbox cwd after evaluation."""
    if hasattr(_sandbox_cwd_local, "path"):
        delattr(_sandbox_cwd_local, "path")


def current_eval_sandbox_cwd() -> Optional[str]:
    """Return sandbox directory for subprocess.run(cwd=...), or None if not in a sandbox context."""
    return getattr(_sandbox_cwd_local, "path", None)


def ensure_venv(venv_dir: str, *, python: Optional[str] = None) -> Path:
    """
    Create venv if missing. Returns venv python path.
    """
    vdir = Path(venv_dir).resolve()
    py = python or sys.executable
    if not (vdir / "bin" / "python").exists():
        vdir.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run([py, "-m", "venv", str(vdir)], check=True)
    return vdir / "bin" / "python"


def _requirements_fingerprint(req_path: Path, *, venv_python: Path) -> str:
    data = req_path.read_bytes()
    h = hashlib.sha1()
    h.update(data)
    h.update(b"\n")
    h.update(sys.version.encode("utf-8", errors="ignore"))
    h.update(b"\n")
    h.update(str(venv_python).encode("utf-8", errors="ignore"))
    return h.hexdigest()[:16]


def _pip_env_with_default_mirror() -> dict:
    """
    Build env for pip subprocesses.
    Default to TUNA mirror, while allowing user-provided env vars to override.
    """
    env = dict(os.environ)
    env.setdefault("PIP_INDEX_URL", _DEFAULT_PIP_INDEX_URL)
    return env


def ensure_requirements(venv_python: Path, requirements_txt: str) -> None:
    req = Path(requirements_txt).resolve()
    if not req.exists():
        raise FileNotFoundError(f"requirements.txt not found: {req}")

    marker = req.parent / f".venv_deps_ok.{_requirements_fingerprint(req, venv_python=venv_python)}"
    if marker.exists():
        return

    # Only install when missing/changed. Keep output quiet to avoid slowing down eval logs.
    subprocess.run(
        [str(venv_python), "-m", "pip", "install", "-q", "-U", "pip"],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        env=_pip_env_with_default_mirror(),
    )
    subprocess.run(
        [str(venv_python), "-m", "pip", "install", "-q", "-r", str(req)],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        env=_pip_env_with_default_mirror(),
    )
    marker.write_text("ok\n", encoding="utf-8")


def run_evaluator_in_venv(
    *,
    venv_dir: str,
    requirements_txt: str,
    evaluator_py: str,
    program_path: str,
    timeout_s: Optional[int] = None,
) -> Tuple[int, str, str]:
    """
    Run evaluator.py PROGRAM_PATH in an isolated venv.
    Returns (returncode, stdout, stderr).
    """
    vpy = ensure_venv(venv_dir)
    ensure_requirements(vpy, requirements_txt)
    cwd = current_eval_sandbox_cwd()
    p = subprocess.run(
        [str(vpy), str(Path(evaluator_py).resolve()), str(Path(program_path).resolve())],
        check=False,
        capture_output=True,
        text=True,
        timeout=timeout_s,
        cwd=cwd,
        env={k: v for k, v in os.environ.items() if k not in ("PYTHONPATH",)},
    )
    return p.returncode, p.stdout or "", p.stderr or ""

