"""Effective run settings and environment records for frozen-model experiments."""

import datetime
import hashlib
import importlib.metadata
import json
import os
import platform
import shlex
import subprocess
import sys
import tempfile
from dataclasses import asdict
from pathlib import Path
from urllib.parse import urlsplit, urlunsplit

from openevolve.prompt.ada_aligned_context import align_ada_context_enabled


def _utc_now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def _write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(dir=path.parent, prefix="." + path.name + ".")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            json.dump(value, stream, indent=2, ensure_ascii=False)
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def _redact(value):
    if isinstance(value, dict):
        return {
            key: "[redacted]" if key.lower().endswith("api_key") or key.lower() in
            ("authorization", "password", "secret", "token") else _redact(item)
            for key, item in value.items()
        }
    if isinstance(value, (list, tuple)):
        return [_redact(item) for item in value]
    return value


def _public_url(value):
    parts = urlsplit(value)
    host = parts.hostname or ""
    if ":" in host:
        host = "[" + host + "]"
    if parts.port:
        host += ":" + str(parts.port)
    return urlunsplit((parts.scheme, host, parts.path, "", ""))


def redact_command(arguments):
    output = []
    hide_next = False
    for argument in arguments:
        if hide_next:
            output.append("[redacted]")
            hide_next = False
        elif argument in ("--openai-api-key", "--api-key"):
            output.append(argument)
            hide_next = True
        elif argument.startswith(("--openai-api-key=", "--api-key=")):
            output.append(argument.split("=", 1)[0] + "=[redacted]")
        else:
            output.append(argument)
    return output


def _command(args, cwd=None):
    try:
        return subprocess.check_output(args, cwd=cwd, stderr=subprocess.DEVNULL, text=True, timeout=5).strip()
    except (OSError, subprocess.SubprocessError):
        return None


def prepare_run_manifest(args, config):
    if not args.save_dir:
        return
    folder = Path(args.save_dir)
    root = Path(__file__).resolve().parents[2]
    endpoint = (args.sglang_base_url or "").rstrip("/")
    sampling_keys = (
        "rollout_temperature", "rollout_top_p", "rollout_top_k", "rollout_max_response_len",
        "rollout_stop", "rollout_stop_token_ids", "rollout_skip_special_tokens",
        "sglang_enable_deterministic_inference",
    )
    sources = {}
    source_paths = {
        "initial_program": args.evolving_gym_initial_program,
        "task_evaluator": args.evolving_gym_evaluator_file,
        "task_config": args.evolving_gym_config_path,
        "entrypoint": root / "openevolve_adapted/only_inference.py",
        "frontier": root / "openevolve_adapted/openevolve/frontier.py",
        "gym": root / "openevolve_adapted/openevolve/evolving_gym/single_task_gym.py",
        "database": root / "openevolve_adapted/openevolve/database.py",
    }
    evaluator_folder = Path(args.evolving_gym_evaluator_file).parent
    for name in ("verify.py", "task_evaluator/evaluator.py", "task_evaluator/wrapper.py", "docker_evaluator/evaluator.py"):
        source_paths["evaluator/" + name] = evaluator_folder / name
    for label, source in source_paths.items():
        if source and Path(source).is_file():
            sources[label] = hashlib.sha256(Path(source).read_bytes().replace(b"\r\n", b"\n")).hexdigest()
    prompt = asdict(config.prompt)
    prompt.pop("evaluator_code_path", None)
    prompt["align_ada_context"] = align_ada_context_enabled(config.prompt)
    identity = _redact({
        "task": args.task,
        "model": args.openai_model if endpoint else str(Path(args.hf_checkpoint).resolve()),
        "backend": "openai-compatible" if endpoint else "sglang-native",
        "endpoint_sha256": hashlib.sha256(endpoint.encode()).hexdigest() if endpoint else None,
        "batch_size": args.batch_size,
        "samples_per_parent": args.n_samples_per_prompt,
        "iterations": args.num_iterations,
        "rollout_seed": args.rollout_seed,
        "search_seed": args.evolving_gym_seed,
        "sampling": {key: getattr(args, key, None) for key in sampling_keys},
        "execution": {key: getattr(args, key, None) for key in (
            "evolving_gym_max_concurrent_evaluations", "evolving_gym_reward_process_type",
            "sglang_server_concurrency", "apply_chat_template", "enable_prompt_optimization",
        )},
        "search": {key: item for key, item in vars(config).items() if key.startswith("search_") or key == "prompt_history_window"},
        "database": {key: item for key, item in vars(config.database).items() if key != "db_path"},
        "prompt": prompt,
        "evaluator": asdict(config.evaluator),
        "source_sha256": sources,
        "api_options": {
            "max_output_tokens": getattr(args, "openai_max_output_tokens", None),
            "thinking": os.environ.get("OPENAI_V4_THINKING", "disabled"),
            "reasoning_effort": os.environ.get("OPENAI_V4_REASONING_EFFORT"),
            "align_ada_context": os.environ.get("ALIGN_ADA_CONTEXT"),
        },
    })
    # Normalize tuple/list representations before comparing a JSON snapshot.
    identity = json.loads(json.dumps(identity))
    manifest = folder / "run_config.json"
    if manifest.exists():
        previous = json.loads(manifest.read_text(encoding="utf-8"))
        if previous.get("identity") != identity:
            raise ValueError("SAVE_DIR belongs to a different model, configuration, or source version; use a fresh directory")
    else:
        if (folder / "program_database/metadata.json").exists():
            raise ValueError("Existing snapshot has no run_config.json; use a fresh SAVE_DIR for a verified run")
        _write_json(manifest, {"schema_version": 1, "created_at_utc": _utc_now(), "identity": identity,
            "api_base": _public_url(endpoint) if endpoint else None,
            "budget_unit": "rollout slots, including invalid programs and evaluation timeouts"})

    environment_path = folder / "environment.json"
    environment = json.loads(environment_path.read_text(encoding="utf-8")) if environment_path.exists() else {"sessions": []}
    environment["sessions"].append({
        "started_at_utc": _utc_now(), "python": sys.version, "platform": platform.platform(),
        "packages": dict(sorted((dist.metadata["Name"], dist.version) for dist in importlib.metadata.distributions() if dist.metadata["Name"])),
        "git_commit": _command(["git", "rev-parse", "HEAD"], root),
        "git_dirty": _command(["git", "-c", "core.autocrlf=true", "-c", "core.filemode=false", "status", "--porcelain", "--untracked-files=no"], root),
        "gpus": _command(["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"]),
        "server": None if endpoint else {"host": args.sglang_router_ip, "port": args.sglang_router_port,
            "tensor_parallel": os.environ.get("TP", "1"),
            "extra_sglang_args": redact_command(shlex.split(os.environ.get("EXTRA_SGLANG_ARGS", "")))},
    })
    _write_json(environment_path, environment)


def write_run_status(save_dir, status, completed_iterations, error_type=None):
    if save_dir:
        _write_json(Path(save_dir) / "run_status.json", {"status": status,
            "completed_iterations": int(completed_iterations), "updated_at_utc": _utc_now(), "error_type": error_type})
