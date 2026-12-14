"""
Inference-only program using sglang engine and batch sampling to evolve programs.
Does not depend on slime, directly uses sglang HTTP API.
"""
import argparse
import atexit
import asyncio
import datetime
import json
import os
import re
import sys
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Union

import httpx
from tqdm import tqdm
from transformers import AutoTokenizer

# Use common path setup module
from openevolve.evolving_gym import SingleTaskEvolvingGym
from openevolve.modular_utils.error_constants import ErrorMessages
from openevolve.run_manifest import prepare_run_manifest, redact_command, write_run_status
from color_pprint import color_print, fancy_box_text


class _TeeStream:
    def __init__(self, primary, secondary):
        self._primary = primary
        self._secondary = secondary

    def write(self, s):
        # stdout/stderr may write in fragments; flush to keep the txt log realtime.
        self._primary.write(s)
        self._secondary.write(s)
        self.flush()

    def flush(self):
        try:
            self._primary.flush()
        except Exception:
            pass
        try:
            self._secondary.flush()
        except Exception:
            pass

    def isatty(self):
        return getattr(self._primary, "isatty", lambda: False)()


def extract_after_current_program(user_txt: str) -> str:
    """截取user_txt中'- Current program -'前后的所有内容（去掉标记本身）"""
    marker = "- Current program -"
    idx = user_txt.find(marker)
    if idx == -1:
        return user_txt 
    
    before = user_txt[:idx].rstrip()
    after = user_txt[idx + len(marker):].lstrip()
    return before, after


def _setup_realtime_txt_log(log_file: str) -> None:
    """Mirror all stdout/stderr to a txt file in real time (tee)."""
    abs_path = os.path.abspath(log_file)
    os.makedirs(os.path.dirname(abs_path), exist_ok=True)

    # line-buffered where supported; we still flush on every write via _TeeStream.
    f = open(abs_path, "a", buffering=1, encoding="utf-8", errors="replace")

    orig_out, orig_err = sys.stdout, sys.stderr
    sys.stdout = _TeeStream(orig_out, f)
    sys.stderr = _TeeStream(orig_err, f)

    def _close():
        try:
            f.flush()
        except Exception:
            pass
        try:
            f.close()
        except Exception:
            pass
        sys.stdout = orig_out
        sys.stderr = orig_err

    atexit.register(_close)

    ts = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f"\n===== LOG START {ts} =====")
    print(f"cmd: {' '.join(redact_command(sys.argv))}")
    print(f"log_file: {abs_path}")


def _save_best_program_record(save_dir: str, best_program: Any, training_step: int) -> None:
    """Mirror Zeta's records/best_program/best_step_* layout."""
    records_dir = os.path.join(
        os.path.abspath(save_dir),
        "records",
        "best_program",
        f"best_step_{training_step}",
    )
    os.makedirs(records_dir, exist_ok=True)

    best_program_path = os.path.join(records_dir, f"best_program_step_{training_step}.py")
    with open(best_program_path, "w", encoding="utf-8") as f:
        f.write(best_program.code)

    metadata = {
        "id": best_program.id,
        "generation": best_program.generation,
        "metrics": best_program.metrics,
        "iteration_found": best_program.iteration_found,
        "training_step": training_step,
        "timestamp": time.time(),
    }
    best_metadata_path = os.path.join(records_dir, f"best_metadata_step_{training_step}.json")
    with open(best_metadata_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

# Task configuration
AVAILABLE_TASKS = {
    "circle_packing_modular": {
        "name": "circle_packing_modular",
        "initial_program": "openevolve_adapted/examples/circle_packing_modular/initial_programs/initial_program.py",
        "evaluator": "openevolve_adapted/examples/circle_packing_modular/evaluators/evaluator_modular.py",
        "config": "openevolve_adapted/examples/circle_packing_modular/configs/config_circle_packing_modular_it_XL.yaml",
    },
    "circle_packing_rect": {
        "name": "circle_packing_rect",
        "initial_program": "openevolve_adapted/examples/circle_packing_rect/initial_programs/initial_program.py",
        "evaluator": "openevolve_adapted/examples/circle_packing_rect/evaluators/evaluator_modular.py",
        "config": "openevolve_adapted/examples/circle_packing_rect/configs/config_circle_packing_rect_it_XL.yaml",
    },
    "hadamard_matrix": {
        "name": "hadamard_matrix",
        "initial_program": "openevolve_adapted/examples/hadamard_matrix/initial_programs/initial_program.py",
        "evaluator": "openevolve_adapted/examples/hadamard_matrix/evaluators/evaluator_modular.py",
        "config": "openevolve_adapted/examples/hadamard_matrix/configs/config_hadamard_matrix_it_XL.yaml",
    },
    "heilbronn_triangle": {
        "name": "heilbronn_triangle",
        "initial_program": "openevolve_adapted/examples/heilbronn_triangle/initial_programs/initial_program.py",
        "evaluator": "openevolve_adapted/examples/heilbronn_triangle/evaluators/evaluator_modular.py",
        "config": "openevolve_adapted/examples/heilbronn_triangle/configs/config_heilbronn_triangle_it_XL.yaml",
    },
    "heilbronn_convex_13": {
        "name": "heilbronn_convex_13",
        "initial_program": "openevolve_adapted/examples/heilbronn_convex_13/initial_programs/initial_program.py",
        "evaluator": "openevolve_adapted/examples/heilbronn_convex_13/evaluators/evaluator_modular.py",
        "config": "openevolve_adapted/examples/heilbronn_convex_13/configs/config_heilbronn_convex_13_it_XL.yaml",
    },
    "minmax_distance_3d14": {
        "name": "minmax_distance_3d14",
        "initial_program": "openevolve_adapted/examples/minmax_distance_3d14/initial_programs/initial_program.py",
        "evaluator": "openevolve_adapted/examples/minmax_distance_3d14/evaluators/evaluator_modular.py",
        "config": "openevolve_adapted/examples/minmax_distance_3d14/configs/config_minmax_distance_3d14_it_XL.yaml",
    },
    "signal_processing": {
        "name": "signal_processing",
        "initial_program": "openevolve_adapted/examples/signal_processing/initial_programs/initial_program.py",
        "evaluator": "openevolve_adapted/examples/signal_processing/evaluators/evaluator_modular.py",
        "config": "openevolve_adapted/examples/signal_processing/configs/config_signal_processing_it_XL.yaml",
    },
    "prism": {
        "name": "prism",
        "initial_program": "openevolve_adapted/examples/prism/initial_programs/initial_program.py",
        "evaluator": "openevolve_adapted/examples/prism/evaluators/evaluator_modular.py",
        "config": "openevolve_adapted/examples/prism/configs/config_prism_it_XL.yaml",
    },
    "eplb": {
        "name": "eplb",
        "initial_program": "openevolve_adapted/examples/eplb/initial_programs/initial_program.py",
        "evaluator": "openevolve_adapted/examples/eplb/evaluators/evaluator_modular.py",
        "config": "openevolve_adapted/examples/eplb/configs/config_eplb_it_XL.yaml",
    },
    "llm_sql": {
        "name": "llm_sql",
        "initial_program": "openevolve_adapted/examples/llm_sql/initial_programs/initial_program.py",
        "evaluator": "openevolve_adapted/examples/llm_sql/evaluators/evaluator_modular.py",
        "config": "openevolve_adapted/examples/llm_sql/configs/config_llm_sql_it_XL.yaml",
    },
    "txn_scheduling": {
        "name": "txn_scheduling",
        "initial_program": "openevolve_adapted/examples/txn_scheduling/initial_programs/initial_program.py",
        "evaluator": "openevolve_adapted/examples/txn_scheduling/evaluators/evaluator_modular.py",
        "config": "openevolve_adapted/examples/txn_scheduling/configs/config_txn_scheduling_it_XL.yaml",
    },
    "third_autocorr_inequality": {
        "name": "third_autocorr_inequality",
        "initial_program": "openevolve_adapted/examples/third_autocorr_inequality/initial_programs/initial_program.py",
        "evaluator": "openevolve_adapted/examples/third_autocorr_inequality/evaluators/evaluator_modular.py",
        "config": "openevolve_adapted/examples/third_autocorr_inequality/configs/config_third_autocorr_inequality_it_XL.yaml",
    },
}


@dataclass
class Sample:
    """Simple sample class for storing generated data"""
    
    class Status(Enum):
        PENDING = "pending"
        COMPLETED = "completed"
        TRUNCATED = "truncated"
        ABORTED = "aborted"
    
    prompt: str = ""
    response: str = ""
    meta_system_prompt: str = ""
    status: Status = Status.PENDING
    index: Optional[int] = None
    reward: Optional[Union[float, Dict[str, Any]]] = None
    metadata: Dict[str, Any] = field(default_factory=dict)
    chat_messages: Optional[List[Dict[str, str]]] = None
    tokens: List[int] = field(default_factory=list)
    response_length: int = 0


def _openai_choice_to_sglang_output(choice: Dict[str, Any]) -> Dict[str, Any]:
    """Map one OpenAI-compatible choice to the dict shape expected by batch_generate."""
    msg = choice.get("message") or {}
    text = msg.get("content")
    if text is None:
        text = ""
    elif not isinstance(text, str):
        text = str(text)
    text = text.strip()
    # DeepSeek reasoner / thinking APIs may leave content empty or put chain-of-thought in reasoning_content.
    if not text and msg.get("reasoning_content"):
        text = str(msg.get("reasoning_content", "")).strip()

    fr = choice.get("finish_reason", "stop")
    if isinstance(fr, dict):
        finish_type = fr.get("type", "stop")
    else:
        finish_type = fr if fr is not None else "stop"
    if not isinstance(finish_type, str):
        finish_type = str(finish_type)

    return {
        "text": text,
        "meta_info": {
            "finish_reason": {"type": finish_type},
        },
    }


class SGLangClient:
    """SGLang HTTP client"""
    
    def __init__(
        self, 
        router_ip: Optional[str] = None, 
        router_port: Optional[int] = None, 
        max_connections: int = 256,
        base_url: Optional[str] = None,
        api_key: Optional[str] = None,
        model: Optional[str] = None,
        openai_max_tokens_cap: Optional[int] = None,
    ):
        """
        Initialize SGLang client
        
        Args:
            router_ip: Router IP address (used if base_url is not provided)
            router_port: Router port (used if base_url is not provided)
            max_connections: Maximum number of connections
            base_url: OpenAI-compatible base URL (e.g., "http://localhost:8000/v1")
                     If provided, router_ip and router_port are ignored
        """
        if base_url is not None:
            # Use OpenAI-compatible base_url
            self.base_url = base_url.rstrip('/')
            # For OpenAI-compatible API, use /v1/chat/completions endpoint
            self.url = f"{self.base_url}/chat/completions"
            self.use_openai_format = True
            self.api_key = api_key
            self.model = model or "default"
            self.openai_max_tokens_cap = openai_max_tokens_cap
        elif router_ip is not None and router_port is not None:
            # Use traditional SGLang format
            self.router_ip = router_ip
            self.router_port = router_port
            self.url = f"http://{router_ip}:{router_port}/generate"
            self.use_openai_format = False
            self.api_key = None
            self.model = model or "default"
            self.openai_max_tokens_cap = None
        else:
            raise ValueError("Either base_url or both router_ip and router_port must be provided")
        
        # trust_env=False: avoid macOS/Cursor proxy env injecting a broken HTTP proxy (403).
        self.client = httpx.AsyncClient(
            limits=httpx.Limits(max_connections=max_connections),
            timeout=httpx.Timeout(None),
            trust_env=False,
            proxy=None,
        )
    
    async def generate(
        self,
        prompt: str,
        tokenizer: Optional[AutoTokenizer],
        sampling_params: Dict[str, Any],
        chat_messages: Optional[List[Dict[str, str]]] = None,
    ) -> Dict[str, Any]:
        """
        Call sglang to generate response
        
        Args:
            prompt: Input prompt
            tokenizer: Tokenizer (can be None if prompt is already tokenized)
            sampling_params: Sampling parameters
            
        Returns:
            Generated result dictionary
        """
        if self.use_openai_format:
            # OpenAI-compatible API format
            # Preserve the native chat structure for cloud APIs instead of forcing
            # a local tokenizer/chat-template string into a single user message.
            req_max = int(sampling_params.get("max_new_tokens", 16384))
            if self.openai_max_tokens_cap is not None:
                req_max = min(req_max, int(self.openai_max_tokens_cap))
            req_max = max(1, req_max)
            payload_messages = chat_messages or [{"role": "user", "content": prompt}]
            payload = {
                "model": self.model,
                "messages": payload_messages,
                "temperature": sampling_params.get("temperature", 1.0),
                "top_p": sampling_params.get("top_p", 1.0),
                "max_tokens": req_max,
            }
            # DeepSeek V4 (official or SiliconFlow): thinking is on by default.
            # OPENAI_V4_THINKING=disabled|enabled|default  (default here: disabled for code evo)
            _model_l = str(self.model or "").lower()
            _is_v4 = ("v4" in _model_l) or _model_l.startswith("deepseek-v4")
            if _is_v4:
                _think = (os.environ.get("OPENAI_V4_THINKING") or "disabled").strip().lower()
                if _think in ("disabled", "0", "false", "off", "non-thinking", "none"):
                    payload["thinking"] = {"type": "disabled"}
                elif _think in ("enabled", "1", "true", "on", "high", "thinking"):
                    payload["thinking"] = {"type": "enabled"}
                    _effort = (os.environ.get("OPENAI_V4_REASONING_EFFORT") or "").strip().lower()
                    if _effort in ("high", "max"):
                        payload["reasoning_effort"] = _effort
                # else: leave API default (thinking enabled)
            headers = {}
            if self.api_key:
                headers["Authorization"] = f"Bearer {self.api_key}"
            
            # Add optional parameters (many cloud APIs reject unknown or unsupported fields — only send top_k when set)
            if "top_k" in sampling_params and sampling_params["top_k"] is not None:
                payload["top_k"] = sampling_params["top_k"]
            if "stop" in sampling_params and sampling_params["stop"]:
                payload["stop"] = sampling_params["stop"]
            
            # Send request (retry transient failures; do not spin on 4xx client errors)
            max_retries = 60
            retry_count = 0
            while retry_count < max_retries:
                try:
                    response = await self.client.post(self.url, json=payload, headers=headers or None)
                    response.raise_for_status()
                    output = response.json()
                    
                    # Convert OpenAI format to SGLang format
                    if "choices" in output and len(output["choices"]) > 0:
                        return _openai_choice_to_sglang_output(output["choices"][0])
                    return {
                        "text": "",
                        "meta_info": {"finish_reason": {"type": "stop"}},
                    }
                except httpx.HTTPStatusError as e:
                    body = ""
                    try:
                        if e.response is not None:
                            body = e.response.text
                    except Exception:
                        body = ""
                    print(
                        f"\n[OpenAI-compatible API] HTTP {e.response.status_code if e.response else '?'} "
                        f"prompt_chars≈{len(prompt)} message_count={len(payload_messages)} max_tokens={req_max}\n"
                        f"Response body: {body[:4000]}{'…' if len(body) > 4000 else ''}"
                    )
                    retry_count += 1
                    if retry_count >= max_retries:
                        raise
                    await asyncio.sleep(1)
                    continue
                except Exception as e:
                    retry_count += 1
                    if retry_count >= max_retries:
                        raise e
                    await asyncio.sleep(1)
                    continue
        else:
            # Traditional SGLang format
            # Tokenize prompt
            if tokenizer is None:
                raise ValueError("tokenizer is None but required for tokenization")
            prompt_token_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
            
            # Prepare payload
            payload = {
                "input_ids": prompt_token_ids,
                "sampling_params": sampling_params,
                "return_logprob": True,
            }
            
            # Send request
            max_retries = 60
            retry_count = 0
            while retry_count < max_retries:
                try:
                    response = await self.client.post(self.url, json=payload)
                    response.raise_for_status()
                    output = response.json()
                    return output
                except Exception as e:
                    retry_count += 1
                    if retry_count >= max_retries:
                        raise e
                    await asyncio.sleep(1)
                    continue
    
    async def close(self):
        """Close the client"""
        await self.client.aclose()


async def batch_generate(
    client: SGLangClient,
    samples: List[Sample],
    tokenizer: Optional[AutoTokenizer],
    sampling_params: Dict[str, Any],
    seed_base: Optional[int] = None,
) -> List[Sample]:
    """
    Batch generate responses
    
    Args:
        client: SGLang client
        samples: Input sample list
        tokenizer: Tokenizer
        sampling_params: Sampling parameters
        seed_base: Base random seed (for deterministic inference)
        
    Returns:
        List of generated samples
    """
    # Create progress bar
    pbar = tqdm(total=len(samples), desc="Batch generation", unit="samples", ncols=100)
    
    async def generate_one(sample: Sample, idx: int) -> Sample:
        """Generate a single sample"""
        try:
            current_params = sampling_params.copy()
            if seed_base is not None and sample.index is not None:
                current_params["sampling_seed"] = seed_base + sample.index
            
            output = await client.generate(
                sample.prompt,
                tokenizer,
                current_params,
                chat_messages=sample.chat_messages,
            )
            
            # Update sample
            sample.response = output.get("text", "")
            sample.response_length = len(output.get("meta_info", {}).get("output_token_logprobs", []))
            
            # Extract tokens (if needed)
            if "output_token_logprobs" in output.get("meta_info", {}):
                sample.tokens = [item[1] for item in output["meta_info"]["output_token_logprobs"]]
            
            # Set status
            finish_reason = output.get("meta_info", {}).get("finish_reason", {})
            finish_type = finish_reason.get("type", "stop")
            if isinstance(finish_type, dict):
                finish_type = finish_type.get("type", "stop")
            if not isinstance(finish_type, str):
                finish_type = str(finish_type) if finish_type is not None else "stop"
            if finish_type == "length":
                sample.status = Sample.Status.TRUNCATED
            elif finish_type in ("abort", "aborted"):
                sample.status = Sample.Status.ABORTED
            else:
                sample.status = Sample.Status.COMPLETED
                
        except Exception as e:
            print(f"\nError generating sample {idx}: {e}")
            sample.status = Sample.Status.ABORTED
            sample.response = ""
            raise
        finally:
            # Update progress bar
            pbar.update(1)
        
        return sample
    
    # Execute all generation tasks concurrently
    tasks = [asyncio.create_task(generate_one(sample, i)) for i, sample in enumerate(samples)]
    try:
        return await asyncio.gather(*tasks)
    except BaseException:
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        raise
    finally:
        pbar.close()


async def batch_evaluate_samples(
    gym: SingleTaskEvolvingGym,
    samples: List[Sample],
    args: argparse.Namespace,
    iteration: int,
    client: SGLangClient,
    prompt_opt_client: Optional[SGLangClient],
    tokenizer: Optional[AutoTokenizer],
    prompt_opt_tokenizer: Optional[AutoTokenizer],
    sampling_params: Dict[str, Any],
) -> List[Sample]:
    """
    Batch evaluate samples in parallel
    
    Args:
        gym: Evolving Gym instance
        samples: List of samples to evaluate
        args: Argument configuration
        iteration: Current iteration number
        client: SGLang client for code generation
        prompt_opt_client: SGLang client for prompt optimization (optional)
        tokenizer: Tokenizer for code generation
        prompt_opt_tokenizer: Tokenizer for prompt optimization (optional)
        sampling_params: Sampling parameters
        
    Returns:
        List of evaluated samples
    """
    # Create progress bar
    pbar = tqdm(total=len(samples), desc="Batch evaluation", unit="samples", ncols=100)

    def classify_zero_score(
        metrics: Optional[Dict[str, Any]],
        artifacts: Optional[Dict[str, Any]] = None,
    ) -> str:
        """Classify score==0 cases for easier runtime debugging."""
        if not isinstance(metrics, dict):
            return "zero_score_unknown(no_metrics)"

        try:
            combined = float(metrics.get("combined_score", 0.0) or 0.0)
        except (TypeError, ValueError):
            return "zero_score_unknown(non_numeric_combined_score)"

        if abs(combined) > 1e-12:
            return "non_zero_score"

        reasons = []

        validity = metrics.get("validity")
        try:
            if validity is not None and float(validity) <= 0.0:
                reasons.append("validity<=0")
        except (TypeError, ValueError):
            pass

        exit_code = metrics.get("program_exit_code")
        try:
            if exit_code is not None and int(exit_code) != 0:
                reasons.append(f"exit_code={int(exit_code)}")
        except (TypeError, ValueError):
            pass

        timeout_flag = metrics.get("program_timeout", metrics.get("timeout", 0))
        try:
            if float(timeout_flag) > 0:
                reasons.append("timeout")
        except (TypeError, ValueError):
            pass

        eval_error = metrics.get("eval_error")
        if isinstance(eval_error, str) and eval_error.strip():
            reasons.append("eval_error")

        if isinstance(artifacts, dict):
            if isinstance(artifacts.get("error"), str) and artifacts.get("error", "").strip():
                reasons.append("artifact_error")
            if isinstance(artifacts.get("error_type"), str) and artifacts.get("error_type", "").strip():
                reasons.append(f"error_type={artifacts['error_type']}")

        if reasons:
            return "likely_error(" + ", ".join(reasons) + ")"
        return "possibly_valid_zero_score"

    def filter_think_content(content: str) -> str:
        """Filter <think> tags and return the content after </think>"""
        if not content:
            return content
        
        # Use regex to match <think>...</think> tags and their content
        # Use non-greedy matching, match the first </think> tag
        pattern = r'(?:<think>.*?</think>|</think>)'
        
        # Find all matching think tags
        matches = list(re.finditer(pattern, content, re.DOTALL))
        
        if not matches:
            # If no think tags are found, return the original content
            return content
        
        # Find the position of the last </think> tag
        last_match = matches[-1]
        end_pos = last_match.end()
        
        # Return the content after </think>
        return content[end_pos:].strip()
    
    async def evaluate_one(sample: Sample, idx: int) -> Sample:
        """Evaluate a single sample"""
        try:
            if sample.status == Sample.Status.COMPLETED or sample.status == Sample.Status.TRUNCATED:
                # Extract generated code
                response_text = sample.response.strip()
                meta_system_prompt = sample.meta_system_prompt.strip()
                parent_program = sample.metadata.get("parent_program")
                
                if parent_program is None:
                    print(f"Sample {idx}: Missing parent_program, skipping evaluation")
                    sample.reward = {"reward": 0.0}
                    return sample
                
                # Evaluate using gym's response_scorer
                result = await gym.response_scorer(response_text, parent_program)
                
                if result is not None and result.child_program is not None:
                    # Get reward (extract combined_score from metrics)
                    combined_score = result.child_metrics.get("combined_score", 0.0)

                    # Get child program's code
                    child_program_code = result.child_program.code
                    
                    # Mirror rollout-side reward payload so frontier state updates can
                    # consume the same fields as the Ray/slime path.
                    sample.reward = {
                        "reward": combined_score,
                        "combined_score": combined_score,
                        "metrics": result.child_metrics,
                        "child_id": getattr(result.child_program, "id", None),
                    }

                    # evolve meta_system_prompt using LLM based on the response_text and the parent_program.prompt
                    if getattr(args, "enable_prompt_optimization", False):
                        try:
                            # Get parent program's prompt if it exists
                            parent_prompt = parent_program.prompt if hasattr(parent_program, 'prompt') and parent_program.prompt else None
                            
                            # Optimize system prompt using LLM (use separate model if available)
                            opt_client = prompt_opt_client if prompt_opt_client is not None else client
                            opt_tokenizer = prompt_opt_tokenizer if prompt_opt_tokenizer is not None else tokenizer
                            if opt_tokenizer is None:
                                print(f"Sample {idx}: Warning: tokenizer is None for prompt optimization, skipping optimization")
                                result.child_program.prompt = meta_system_prompt
                            else:
                                # Filter think content from response_text
                                response_text = filter_think_content(response_text)
                                
                                optimized_system_prompt = await optimize_system_prompt(
                                    client=opt_client,
                                    tokenizer=opt_tokenizer,
                                    original_system_txt=meta_system_prompt,
                                    parent_program_prompt=parent_prompt,
                                    parent_program_code=parent_program.code,
                                    response_text=response_text,
                                    child_program_code=child_program_code,
                                    reward=combined_score,
                                    child_metrics=result.child_metrics,
                                    sampling_params=sampling_params,
                                )
                                print("\n")
                                print(fancy_box_text(meta_system_prompt, optimized_system_prompt, title=f"Sample {idx}: SYSTEM PROMPTS"))

                                # Save optimized prompt to child_program.prompt
                                result.child_program.prompt = optimized_system_prompt
                                
                                # print(f"Sample {idx}: System prompt optimized and saved to child_program.prompt")
                        except Exception as e:
                            print(f"Sample {idx}: Error optimizing system prompt: {e}")
                            import traceback
                            traceback.print_exc()
                            # If optimization fails, use original meta_system_prompt
                            result.child_program.prompt = meta_system_prompt
                    else:
                        # If optimization is not enabled, use original meta_system_prompt
                        result.child_program.prompt = meta_system_prompt
                    
                    # Add child program to temporary cache (will be moved to main database by update_database_from_temp)
                    gym.database.add_temp(result.child_program, iteration=iteration)
                    
                    
                    if combined_score < 0:
                        # Print error information when combined_score is negative
                        error_msg = ErrorMessages.get_message(combined_score)
                        error_info_parts = [f"\nSample {idx}: combined_score = {combined_score:.6f}, status = {sample.status.value}, ERROR: {error_msg}"]
                        
                        # Add error details from artifacts if available
                        if result.artifacts:
                            if "error" in result.artifacts:
                                error_info_parts.append(f"  Error details: {result.artifacts['error']}")
                            if "error_type" in result.artifacts:
                                error_info_parts.append(f"  Error type: {result.artifacts['error_type']}")
                        
                        # Add timeout information if available
                        if result.child_metrics and result.child_metrics.get("timeout"):
                            error_info_parts.append("  Timeout occurred during evaluation")
                        
                        print(color_print("\n".join(error_info_parts), 'red', bold=False))
                    elif abs(combined_score) <= 1e-12:
                        zero_diag = classify_zero_score(result.child_metrics, result.artifacts)
                        print(
                            color_print(
                                f"\nSample {idx}: combined_score = {combined_score:.6f}, status = {sample.status.value}, WARNING: {zero_diag}",
                                'yellow',
                                bold=False,
                            )
                        )
                    else:
                        print(color_print(f'\nSample {idx}: combined_score = {combined_score:.6f}, status = {sample.status.value}', 'green', bold=False))
                else:
                    sample.reward = {"reward": 0.0}
                    print(color_print(f"\nSample {idx}: Evaluation failed, reward = 0.0", 'red', bold=False))
            else:
                print(color_print(f"\nSample {idx}: Generation failed, status = {sample.status.value}", 'red', bold=False))
                sample.reward = {"reward": 0.0}
        except Exception as e:
            print(f"Sample {idx} evaluation error: {e}")
            import traceback
            traceback.print_exc()
            sample.reward = {"reward": 0.0}
        finally:
            # Update progress bar
            pbar.update(1)
        
        return sample
    
    # Execute all evaluation tasks concurrently
    tasks = [evaluate_one(sample, i) for i, sample in enumerate(samples)]
    results = await asyncio.gather(*tasks)
    
    # Close progress bar
    pbar.close()
    
    return results

# ## Parent Program's Prompt:
# {parent_program_prompt if parent_program_prompt else "None (this is the first generation program)"}

async def optimize_system_prompt(
    client: SGLangClient,
    tokenizer: Optional[AutoTokenizer],
    original_system_txt: str,
    parent_program_prompt: Optional[str],
    parent_program_code: str,
    response_text: str,
    child_program_code: str,
    reward: float,
    child_metrics: Dict[str, Any],
    sampling_params: Dict[str, Any],
) -> str:
    """
    Optimize system prompt using LLM
    
    Args:
        client: SGLang client
        tokenizer: Tokenizer
        original_system_txt: Original system prompt
        parent_program_prompt: Parent program's prompt (if exists)
        parent_program_code: Parent program's code
        response_text: Response text
        child_program_code: Child program's code
        reward: Evaluation reward score
        child_metrics: Child program's evaluation metrics
        sampling_params: Sampling parameters
        
    Returns:
        Optimized system prompt
    """
    # Build optimization prompt
    optimization_prompt = f"""You are a system prompt optimization expert. Your task is to optimize the system prompt based on code generation results and evaluation feedback to improve future code generation quality.

## Original System Prompt:
{original_system_txt}

## Parent Program's Code (pp):
```python
{parent_program_code}  
```

## LLM Response for New Code Generation (r):
```text
{response_text}
```

## Generated New Code (cp):
```python
{child_program_code if len(child_program_code) > 0 else "Omit."}
```

## Evaluation Results:
- Combined Score: {reward:.6f} (<=0.0 means the new code is not valid)
- Detailed Metrics: {json.dumps(child_metrics, indent=2, ensure_ascii=False)[:1000]}
Note that the Combined Score is computed as s(pp, r) based on the following rules:
* s(pp,r) = -0.4, if no diff blocks are found in r;
* s(pp,r) = -0.3, elif no valid changes (cp≡pp);
* s(pp,r) = -0.2, elif no solution;
* s(pp,r) = -0.1, elif invalid solution;
* s(pp,r) = E(cp), otherwise.
Where, pp denotes the parent program's code, r is a LLM response, cp = cp(pp, r) is a child program produced by the parser, and E is an evaluator function.

## Task Requirements:
Please analyze the above information and optimize the original system prompt. The optimized prompt should:
1. **Preserve Core Elements**: Retain all essential requirements, constraints, and critical information from the original prompt
2. **Evidence-Based Enhancement**: Use evaluation metrics to identify specific weaknesses and strengthen corresponding guidance (e.g., if syntax errors are common, emphasize code structure requirements)
3. **Adaptive Learning**: 
   - For high rewards (>0): Extract and codify successful patterns, best practices, and effective strategies
   - For low rewards (≤0): Diagnose failure modes and add targeted constraints or examples to prevent similar issues
4. **Maintain Usability**: Ensure the prompt remains clear, actionable, and directly executable without ambiguity
5. **Incremental Refinement**: Make focused, targeted improvements rather than wholesale rewrites; aim for concise yet comprehensive guidance

Please directly output the optimized system prompt without any explanations or additional text. Your answer MUST be in a JSON format like this:
```json
{{
    "optimized_system_prompt": "..."
}}
```
"""

    try:
        # Apply chat template if needed
        if tokenizer is not None and hasattr(tokenizer, "apply_chat_template"):
            messages = [
                {"role": "user", "content": optimization_prompt}
            ]
            prompt_str = tokenizer.apply_chat_template(
                messages,
                tools=None,
                tokenize=False,
                add_generation_prompt=True
            )
        else:
            prompt_str = optimization_prompt
        
        # Use lower temperature for more stable optimization results
        optimization_params = sampling_params.copy()
        optimization_params["temperature"] = 0.3
        optimization_params["max_new_tokens"] = min(2048, sampling_params.get("max_new_tokens", 16384))
        
        # Call LLM to generate optimized prompt
        output = await client.generate(prompt_str, tokenizer, optimization_params)
        optimized_prompt = output.get("text", "").strip()

        # Parse the optimized prompt
        try:
            # Try to extract JSON from the response (may be wrapped in markdown code blocks)
            # Remove markdown code blocks if present
            json_match = re.search(r'```(?:json)?\s*(\{.*?\})\s*```', optimized_prompt, re.DOTALL)
            if json_match:
                json_str = json_match.group(1)
            else:
                # Try to find JSON object directly
                json_match = re.search(r'\{.*"optimized_system_prompt".*\}', optimized_prompt, re.DOTALL)
                if json_match:
                    json_str = json_match.group(0)
                else:
                    json_str = optimized_prompt
            
            # Parse JSON and extract optimized_system_prompt
            parsed = json.loads(json_str)
            if isinstance(parsed, dict) and "optimized_system_prompt" in parsed:
                optimized_prompt = parsed["optimized_system_prompt"].strip()
        except (json.JSONDecodeError, AttributeError, KeyError) as e:
            # If parsing fails, use the raw response (may still be valid)
            print(f"Warning: Failed to parse optimized prompt as JSON: {e}")
            # Try to use the raw response if it's not empty
            if not optimized_prompt:
                return original_system_txt
        
        # If empty result, return original prompt
        if not optimized_prompt:
            return original_system_txt
        
        return optimized_prompt
        
    except Exception as e:
        print(f"Error optimizing system prompt: {e}")
        import traceback
        traceback.print_exc()
        # Return original prompt on error
        return original_system_txt


async def inference_evolve(
    args: argparse.Namespace,
    gym: SingleTaskEvolvingGym,
    batch_size: int,
    n_samples_per_prompt: int,
    num_iterations: int,
    start_iteration: int = 0,
) -> None:
    """
    Evolve programs using inference
    
    Args:
        args: Argument configuration
        gym: Evolving Gym instance
        batch_size: Number of prompts per batch
        n_samples_per_prompt: Number of samples generated per prompt
        num_iterations: Number of iterations
        start_iteration: 0-based index to resume from (inclusive)
    """
    # Initialize tokenizer for code generation
    tokenizer = None
    if args.hf_checkpoint is not None:
        tokenizer = AutoTokenizer.from_pretrained(args.hf_checkpoint, trust_remote_code=True)
    
    # Initialize SGLang client for code generation
    max_connections = getattr(args, "sglang_server_concurrency", 256)
    if args.sglang_base_url is not None:
        print(f"Initializing code generation client with base_url: {args.sglang_base_url}")
        client = SGLangClient(
            base_url=args.sglang_base_url,
            max_connections=max_connections,
            api_key=args.openai_api_key,
            model=args.openai_model,
            openai_max_tokens_cap=getattr(args, "openai_max_output_tokens", None),
        )
    else:
        print(f"Initializing code generation client with router: {args.sglang_router_ip}:{args.sglang_router_port}")
        client = SGLangClient(args.sglang_router_ip, args.sglang_router_port, max_connections)
    
    # Initialize tokenizer and client for prompt optimization (separate model)
    prompt_opt_tokenizer = None
    prompt_opt_client = None
    if getattr(args, "enable_prompt_optimization", False):
        if args.prompt_opt_hf_checkpoint is not None:
            print(f"Initializing prompt optimization model...")
            print(f"  Checkpoint: {args.prompt_opt_hf_checkpoint}")
            if args.prompt_opt_sglang_base_url is not None:
                print(f"  Base URL: {args.prompt_opt_sglang_base_url}")
                prompt_opt_tokenizer = AutoTokenizer.from_pretrained(args.prompt_opt_hf_checkpoint, trust_remote_code=True)
                prompt_opt_client = SGLangClient(
                    base_url=args.prompt_opt_sglang_base_url,
                    max_connections=max_connections,
                    api_key=args.openai_api_key,
                    model=args.openai_model,
                    openai_max_tokens_cap=getattr(args, "openai_max_output_tokens", None),
                )
            else:
                print(f"  Router IP: {args.prompt_opt_sglang_router_ip}")
                print(f"  Router Port: {args.prompt_opt_sglang_router_port}")
                prompt_opt_tokenizer = AutoTokenizer.from_pretrained(args.prompt_opt_hf_checkpoint, trust_remote_code=True)
                prompt_opt_client = SGLangClient(args.prompt_opt_sglang_router_ip, args.prompt_opt_sglang_router_port, max_connections)
        else:
            print(f"Warning: enable_prompt_optimization is True but prompt_opt_hf_checkpoint is None, skipping prompt optimization model initialization")
    
    try:
        # Set sampling parameters
        sampling_params = {
            "temperature": args.rollout_temperature,
            "top_p": args.rollout_top_p,
            "top_k": args.rollout_top_k if args.rollout_top_k > 0 else None,
            "max_new_tokens": args.rollout_max_response_len,
            "stop": args.rollout_stop if args.rollout_stop else None,
            "stop_token_ids": args.rollout_stop_token_ids if args.rollout_stop_token_ids else None,
            "skip_special_tokens": args.rollout_skip_special_tokens,
            "no_stop_trim": True,
            "spaces_between_special_tokens": False,
        }
        print(f"sampling_params: {sampling_params}")
        # Remove None values
        sampling_params = {k: v for k, v in sampling_params.items() if v is not None}
        
        seed_base = args.rollout_seed if getattr(args, "sglang_enable_deterministic_inference", False) else None
        
        start_iteration = max(0, min(int(start_iteration), int(num_iterations)))
        print(
            f"Starting inference evolution, batch_size={batch_size}, "
            f"n_samples_per_prompt={n_samples_per_prompt}, "
            f"num_iterations={num_iterations}, start_iteration={start_iteration}"
        )
        if start_iteration >= num_iterations:
            print(f"Nothing to do: start_iteration={start_iteration} >= num_iterations={num_iterations}")
            return
        

        fixed_program_txt = ""
        for iteration in range(start_iteration, num_iterations):
            print(f"\n=== Iteration {iteration + 1}/{num_iterations} ===")
            start_time = time.time()

            # Frontier search: pre-select rollout parents before
            # building prompts, instead of falling back to plain database sampling.
            if hasattr(gym, "begin_rollout"):
                gym.begin_rollout(iteration, batch_size)
                frontier_batch = getattr(gym, "_last_frontier_parent_batch", None) or []
                if frontier_batch:
                    print(f"Frontier-selected parents for rollout {iteration}:")
                    for item in frontier_batch:
                        zero_note = ""
                        v_value = float(item.get("V", 0.0))
                        if abs(v_value) <= 1e-12:
                            parent_id = item.get("parent")
                            parent_program = gym.database.get(parent_id) if parent_id else None
                            parent_metrics = getattr(parent_program, "metrics", {}) if parent_program is not None else {}
                            validity = parent_metrics.get("validity")
                            exit_code = parent_metrics.get("program_exit_code")
                            eval_error = parent_metrics.get("eval_error")
                            timeout_flag = parent_metrics.get("program_timeout", parent_metrics.get("timeout", 0))

                            reasons = []
                            try:
                                if validity is not None and float(validity) <= 0.0:
                                    reasons.append("validity<=0")
                            except (TypeError, ValueError):
                                pass
                            try:
                                if exit_code is not None and int(exit_code) != 0:
                                    reasons.append(f"exit_code={int(exit_code)}")
                            except (TypeError, ValueError):
                                pass
                            try:
                                if float(timeout_flag) > 0:
                                    reasons.append("timeout")
                            except (TypeError, ValueError):
                                pass
                            if isinstance(eval_error, str) and eval_error.strip():
                                reasons.append("eval_error")

                            if reasons:
                                zero_note = " [V0:likely_error " + ",".join(reasons) + "]"
                            else:
                                zero_note = " [V0:possibly_valid_zero_score]"

                        print(
                            "  "
                            f"parent={item.get('parent')} "
                            f"V={v_value:.6f} "
                            f"frontier={float(item.get('frontier', 0.0)):.6f} "
                            f"visit={int(item.get('visit', 0))} "
                            f"delta_max={float(item.get('delta_max', 0.0)):.6f}"
                            f"{zero_note}"
                        )
            
            # Generate prompt samples
            all_samples = []
            prompt_groups = []
            for prompt_slot in range(batch_size):
                prompt_dict, parent_program = gym.problem_generator()
                system_txt = prompt_dict.get("system") or ""
                user_txt = prompt_dict.get("user") or ""
                meta_system_prompt, program_txt = extract_after_current_program(user_txt)
                
                # if iteration == 0 and fixed_program_txt == "":
                #     fixed_program_txt = program_txt
                # program_txt = fixed_program_txt

                # Match the normal Zeta/slime prompt path by default: use the freshly
                # generated prompt from gym.problem_generator() each rollout.
                # Only reuse parent_program.prompt when prompt optimization is explicitly enabled.
                if (
                    getattr(args, "enable_prompt_optimization", False)
                    and getattr(parent_program, "prompt", None) is not None
                ):
                    meta_system_prompt = parent_program.prompt
                user_txt = meta_system_prompt + "\n\n\n\n\n- Current program -\n" + program_txt
                
                api_chat_messages = []
                if system_txt:
                    api_chat_messages.append({"role": "system", "content": system_txt})
                if user_txt:
                    api_chat_messages.append({"role": "user", "content": user_txt})

                # For OpenAI-compatible APIs, keep native chat messages and avoid
                # wrapping them with the local checkpoint's chat template.
                if args.sglang_base_url is not None:
                    prompt_str = (system_txt + "\n\n" + user_txt).strip()
                elif args.apply_chat_template and tokenizer is not None:
                    prompt_str = tokenizer.apply_chat_template(
                        api_chat_messages,
                        tools=None,
                        tokenize=False,
                        add_generation_prompt=True
                    )
                else:
                    prompt_str = (system_txt + "\n\n" + user_txt).strip()
                
                # Create n_samples_per_prompt samples for each prompt
                prompt_group = []
                for j in range(n_samples_per_prompt):
                    sample = Sample(
                        prompt=prompt_str,
                        meta_system_prompt=meta_system_prompt,
                        index=iteration * batch_size * n_samples_per_prompt + len(all_samples),
                        metadata={
                            "parent_program": parent_program,
                            "evolving_gym": True,
                            "iteration": iteration,
                            "evolving_gym_prompt_slot": prompt_slot,
                        },
                        chat_messages=api_chat_messages if args.sglang_base_url is not None else None,
                    )
                    all_samples.append(sample)
                    prompt_group.append(sample)
                prompt_groups.append(prompt_group)
            
            print(f"Generated {len(all_samples)} samples ({batch_size} prompts × {n_samples_per_prompt} samples/prompt)")
            
            # Batch generate responses
            # OpenAI-compatible API path uses native chat messages and does not need a local tokenizer.
            if tokenizer is None and args.sglang_base_url is None:
                raise ValueError("tokenizer is None but required for code generation. Please specify --hf-checkpoint")
            print("Starting batch generation...")
            generated_samples = await batch_generate(
                client, all_samples, tokenizer, sampling_params, seed_base
            )
            
            # Evaluate samples and update database (in parallel)
            print("Starting parallel sample evaluation...")
            evaluated_samples = await batch_evaluate_samples(
                gym=gym,
                samples=generated_samples,
                args=args,
                iteration=iteration,
                client=client,
                prompt_opt_client=prompt_opt_client,
                tokenizer=tokenizer,
                prompt_opt_tokenizer=prompt_opt_tokenizer,
                sampling_params=sampling_params,
            )

            # Close the frontier loop like the Ray/slime path: update visit_count /
            # delta_max from this rollout's prompt-grouped children before DB insert.
            evaluated_prompt_groups = []
            cursor = 0
            for group in prompt_groups:
                group_len = len(group)
                evaluated_prompt_groups.append(
                    evaluated_samples[cursor:cursor + group_len]
                )
                cursor += group_len
            if hasattr(gym, "update_frontier_state_after_rollout"):
                gym.update_frontier_state_after_rollout(evaluated_prompt_groups)
            
            # Update database (from temporary cache)
            gym.database.update_database_from_temp(verbose=True)
            
            # Statistics
            successful_samples = [
                s for s in evaluated_samples 
                if s.status == Sample.Status.COMPLETED or s.status == Sample.Status.TRUNCATED
            ]
            rewards = []
            for s in successful_samples:
                if s.reward is not None:
                    if isinstance(s.reward, dict):
                        rewards.append(s.reward.get("reward", 0.0))
                    else:
                        rewards.append(float(s.reward))
            
            elapsed_time = time.time() - start_time
            print(f"\nIteration {iteration + 1} completed, elapsed time: {elapsed_time:.2f} seconds")
            print(f"Database size: {len(gym.database.programs)}")
            print(f"Successfully generated samples: {len(successful_samples)}/{len(evaluated_samples)}")
            if rewards:
                print(f"Average reward: {sum(rewards)/len(rewards):.6f}")
                print(f"Max reward: {max(rewards):.6f}")
                print(f"Min reward: {min(rewards):.6f}")
                positive_rewards = [r for r in rewards if r > 0]
                if positive_rewards:
                    print(f"Positive reward samples: {len(positive_rewards)}/{len(rewards)}")
                    print(f"Success rate: {len(positive_rewards)/len(rewards)*100:.2f}%")

            for island_id, island in enumerate(gym.database.islands):
                island_programs = [gym.database.programs[pid] for pid in island if pid in gym.database.programs]
                if not island_programs:
                    continue
                
                # Get best program for this island
                best_program_id = gym.database.island_best_programs[island_id] if island_id < len(gym.database.island_best_programs) else None
                best_program = gym.database.programs.get(best_program_id) if best_program_id else None
                
                # Calculate statistics
                scores = [p.metrics.get('combined_score', 0.0) for p in island_programs]
                avg_score = sum(scores) / len(scores) if scores else 0.0
                best_score = best_program.metrics.get('combined_score', 0.0) if best_program else 0.0
                best_gen = best_program.generation if best_program else 0
                best_id_short = best_program.id[:16] if best_program else "None"
                
                print(f"Island {island_id}: {len(island_programs)} programs, best={best_score:.6f}, avg={avg_score:.6f}, gen={best_gen} (best: {best_id_short}...)")
            
            # Print best program
            if gym.database.best_program_id:
                best_program = gym.database.programs.get(gym.database.best_program_id)
                if best_program:
                    best_score = best_program.metrics.get("combined_score", 0.0)
                    print("==="*30)
                    print(f"\nCurrent best program:")
                    print(f"  ID: {best_program.id[:16]}...")
                    print(f"  From generation: {best_program.generation}")
                    print(f"  Found in Iteration: {best_program.iteration_found}")
                    print(f"  Score: {best_score:.6f}")
                    print(f"  Metrics: {best_program.metrics}")
                    print("==="*30)
                    if args.save_dir:
                        try:
                            _save_best_program_record(args.save_dir, best_program, iteration)
                        except Exception as e:
                            print(f"[WARNING] best_program record save failed: {e}")
            
            # Save checkpoint (if save path is specified)
            if args.save_dir:
                # Check if we need to save (based on save_interval)
                should_save = False
                if args.save_interval is None:
                    # Only save on last iteration
                    should_save = (iteration + 1 == num_iterations)
                else:
                    # Save based on interval
                    should_save = ((iteration + 1) % args.save_interval == 0) or (iteration + 1 == num_iterations)
                
                if should_save:
                    save_path = f"{args.save_dir}/inference_checkpoint_{iteration + 1}"
                    os.makedirs(save_path, exist_ok=True)
                    
                    # Save best program
                    if gym.database.best_program_id:
                        best_program = gym.database.programs.get(gym.database.best_program_id)
                        if best_program:
                            best_score = best_program.metrics.get("combined_score", 0.0)
                            # Filename format: best_program_iter_{iteration}_score_{score}.py
                            score_str = f"{best_score:.6f}".replace(".", "_")
                            best_program_filename = f"best_program_iter_{iteration + 1}_score_{score_str}.py"
                            best_program_path = os.path.join(save_path, best_program_filename)
                            with open(best_program_path, "w") as f:
                                f.write(best_program.code)
                            print(f"Saved best program to: {best_program_path}")
                            
                            # Save best program info
                            best_info = {
                                "id": best_program.id,
                                "metrics": best_program.metrics,
                                "generation": best_program.generation,
                                "parent_id": best_program.parent_id,
                                "iteration": iteration + 1,
                                "iteration_found": best_program.iteration_found,
                                "prompt": best_program.prompt,
                            }
                            best_info_path = os.path.join(save_path, "best_program_info.json")
                            with open(best_info_path, "w") as f:
                                json.dump(best_info, f, indent=2)
                            print(f"Saved best program info to: {best_info_path}")
                    else:
                        print(f"[WARNING] No best program found at iteration {iteration + 1}")
                    
                    # Save statistics
                    stats = {
                        "iteration": iteration + 1,
                        "database_size": len(gym.database.programs),
                        "successful_samples": len(successful_samples),
                        "total_samples": len(generated_samples),
                        "avg_reward": sum(rewards)/len(rewards) if rewards else 0.0,
                        "max_reward": max(rewards) if rewards else 0.0,
                        "min_reward": min(rewards) if rewards else 0.0,
                        "elapsed_time": elapsed_time,
                    }
                    stats_path = os.path.join(save_path, "stats.json")
                    with open(stats_path, "w") as f:
                        json.dump(stats, f, indent=2)
                    print(f"Saved statistics to: {stats_path}")

            _dbp = getattr(gym.database.config, "db_path", None)
            if _dbp:
                gym.save_database(iteration=iteration + 1)
                print(f"Saved program database to: {_dbp}")
            write_run_status(args.save_dir, "running", iteration + 1)
            
            # Optional: Check and execute database reinitialization
            if hasattr(gym, "check_and_reinit_database"):
                reinit_happened = await gym.check_and_reinit_database(
                    current_step=iteration,
                    add_historical_good_programs=getattr(args, "evolving_gym_add_historical_programs", 0),
                    verbose=True
                )
                if reinit_happened:
                    print(f"🔄 Database has been reinitialized!")

        _dbp = getattr(gym.database.config, "db_path", None)
        if _dbp:
            gym.save_database(iteration=num_iterations)
            print(f"Final program database snapshot: {_dbp}")
    
    finally:
        # Close clients
        await client.close()
        if prompt_opt_client is not None:
            await prompt_opt_client.close()


def parse_args():
    """Parse command line arguments"""
    parser = argparse.ArgumentParser(
        description="Inference-only program using sglang engine and batch sampling to evolve programs",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=f"""
Available tasks:
{chr(10).join(f'  - {name}' for name in AVAILABLE_TASKS.keys())}

Example usage:
  python only_inference.py --task circle_packing_modular --hf-checkpoint <path> --sglang-router-ip <ip> --sglang-router-port <port>
        """
    )
    
    # Task selection (alternative to manually specifying paths)
    parser.add_argument(
        "--task", 
        type=str, 
        choices=list(AVAILABLE_TASKS.keys()),
        default="circle_packing_modular",
        help=f"Select task (available tasks: {', '.join(AVAILABLE_TASKS.keys())})"
    )
    
    # Required parameters
    parser.add_argument("--hf-checkpoint", type=str, default=None, help="HuggingFace checkpoint path (for code generation)")
    
    # SGLang connection parameters (either use base_url or router_ip+router_port)
    parser.add_argument("--sglang-base-url", type=str, default=None, help="OpenAI-compatible base URL for SGLang (e.g., http://localhost:8000/v1). If provided, --sglang-router-ip and --sglang-router-port are ignored")
    parser.add_argument("--openai-api-key", type=str, default=os.environ.get("OPENAI_API_KEY"), help="API key for OpenAI-compatible base_url requests")
    parser.add_argument("--openai-model", type=str, default=os.environ.get("OPENAI_API_MODEL", "deepseek-chat"), help="Model name for OpenAI-compatible base_url requests")
    parser.add_argument(
        "--openai-max-output-tokens",
        type=int,
        default=None,
        help="Cap max_tokens for OpenAI-compatible requests (helps avoid 400 when prompt+max_tokens exceeds context).",
    )
    parser.add_argument("--sglang-router-ip", type=str, default="localhost", help="SGLang router IP address (for code generation, ignored if --sglang-base-url is provided)")
    parser.add_argument("--sglang-router-port", type=int, default=30000, help="SGLang router port (for code generation, ignored if --sglang-base-url is provided)")
    
    # Prompt optimization model parameters (separate from code generation model)
    parser.add_argument("--prompt-opt-hf-checkpoint", type=str, default=None, help="HuggingFace checkpoint path for prompt optimization (defaults to --hf-checkpoint if not specified)")
    parser.add_argument("--prompt-opt-sglang-base-url", type=str, default=None, help="OpenAI-compatible base URL for prompt optimization (e.g., http://localhost:8000/v1). If provided, --prompt-opt-sglang-router-ip and --prompt-opt-sglang-router-port are ignored")
    parser.add_argument("--prompt-opt-sglang-router-ip", type=str, default=None, help="SGLang router IP address for prompt optimization (defaults to --sglang-router-ip if not specified, ignored if --prompt-opt-sglang-base-url is provided)")
    parser.add_argument("--prompt-opt-sglang-router-port", type=int, default=None, help="SGLang router port for prompt optimization (defaults to --sglang-router-port if not specified, ignored if --prompt-opt-sglang-base-url is provided)")
    
    # Optional: manually specify paths (if not using --task)
    parser.add_argument("--evolving-gym-initial-program", type=str, default=None, help="Initial program path (if not using --task)")
    parser.add_argument("--evolving-gym-evaluator-file", type=str, default=None, help="Evaluator file path (if not using --task)")
    
    # Inference parameters
    parser.add_argument("--batch-size", type=int, default=32, help="Number of distinct parents per iteration (B)")
    parser.add_argument("--n-samples-per-prompt", type=int, default=16, help="Number of children sampled per parent (M)")
    parser.add_argument("--num-iterations", type=int, default=60, help="Number of iterations")
    
    # Sampling parameters
    parser.add_argument("--rollout-temperature", type=float, default=1, help="Sampling temperature")
    parser.add_argument("--rollout-top-p", type=float, default=1, help="Top-p sampling")
    parser.add_argument("--rollout-top-k", type=int, default=-1, help="Top-k sampling")
    parser.add_argument("--rollout-max-response-len", type=int, default=16384, help="Maximum response length")
    parser.add_argument("--rollout-stop", type=str, nargs="+", default=None, help="Stop words")
    parser.add_argument("--rollout-stop-token-ids", type=int, nargs="+", default=None, help="Stop token IDs")
    parser.add_argument("--rollout-skip-special-tokens", action="store_true", help="Skip special tokens")
    parser.add_argument("--rollout-seed", type=int, default=42, help="Random seed")
    
    # Evolving Gym parameters
    parser.add_argument("--evolving-gym-config-path", type=str, default=None, help="Evolving Gym config file path")
    parser.add_argument("--evolving-gym-exp-config", type=str, default=None, help="Experiment YAML to export as OPENEVOLVE_EXP_CONFIG (e.g. configs/paper/zetaevolve.yaml)")
    parser.add_argument("--evolving-gym-max-concurrent-evaluations", type=int, default=4, help="Maximum concurrent evaluations")
    parser.add_argument("--evolving-gym-reward-process-type", type=str, default="original_reward", help="Reward processing type")
    parser.add_argument("--evolving-gym-seed", type=int, default=None, help="Evolving Gym random seed")
    
    # Other parameters
    parser.add_argument("--apply-chat-template", action="store_true", default=True, help="Apply chat template")
    parser.add_argument("--sglang-enable-deterministic-inference", action="store_true", help="Enable deterministic inference")
    parser.add_argument("--sglang-server-concurrency", type=int, default=256, help="SGLang server concurrency")
    parser.add_argument("--enable-prompt-optimization", action="store_true", default=False, help="Enable LLM-based system prompt optimization")
    
    # Save parameters
    parser.add_argument("--save-dir", type=str, default="Results", help="Directory path to save checkpoints")
    parser.add_argument("--save-interval", type=int, default=10, help="Save every N iterations (None means only save at the end)")
    parser.add_argument(
        "--no-program-database-disk",
        action="store_true",
        help="Do not write OpenEvolve program_database/ under --save-dir (default: write programs/*.json with full metrics, like Ray training).",
    )
    parser.add_argument(
        "--log-file",
        type=str,
        default=None,
        help="Write stdout/stderr to this txt file in real time (tee). If not set, a default file is created under --save-dir/logs/.",
    )
    
    args = parser.parse_args()

    # Setup realtime txt logging as early as possible (captures prints/exceptions below).
    if args.log_file is None:
        # Put logs under save-dir by default.
        log_base_dir = args.save_dir if args.save_dir else os.path.dirname(os.path.abspath(__file__))
        log_dir = os.path.join(log_base_dir, "logs")
        ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        task_name = args.task or "custom"
        args.log_file = os.path.join(log_dir, f"only_inference_{task_name}_{ts}.txt")
    if args.log_file:
        _setup_realtime_txt_log(args.log_file)
    
    # If task is specified, automatically set paths
    if args.task:
        task_config = AVAILABLE_TASKS[args.task]
        # Get script directory
        script_dir = os.path.dirname(os.path.abspath(__file__))
        current = script_dir
        while current != os.path.dirname(current):
            if os.path.exists(os.path.join(current, "openevolve_adapted")):
                project_root = current
                break
            current = os.path.dirname(current)
        else:
            project_root = script_dir
        
        # Set paths
        if not args.evolving_gym_initial_program:
            # Try multiple possible paths
            possible_paths = [
                os.path.join(project_root, task_config["initial_program"]),
                os.path.join(script_dir, task_config["initial_program"]),
                task_config["initial_program"],
            ]
            for path in possible_paths:
                if os.path.exists(path):
                    args.evolving_gym_initial_program = os.path.abspath(path)
                    break
            else:
                args.evolving_gym_initial_program = os.path.abspath(possible_paths[0])
        
        if not args.evolving_gym_evaluator_file:
            possible_paths = [
                os.path.join(project_root, task_config["evaluator"]),
                os.path.join(script_dir, task_config["evaluator"]),
                task_config["evaluator"],
            ]
            for path in possible_paths:
                if os.path.exists(path):
                    args.evolving_gym_evaluator_file = os.path.abspath(path)
                    break
            else:
                args.evolving_gym_evaluator_file = os.path.abspath(possible_paths[0])
        
        if not args.evolving_gym_config_path:
            possible_paths = [
                os.path.join(project_root, task_config["config"]),
                os.path.join(script_dir, task_config["config"]),
                task_config["config"],
            ]
            for path in possible_paths:
                if os.path.exists(path):
                    args.evolving_gym_config_path = os.path.abspath(path)
                    break
        
        print(f"Selected task: {args.task}")
        print(f"  Initial program: {args.evolving_gym_initial_program}")
        print(f"  Evaluator: {args.evolving_gym_evaluator_file}")
        if args.evolving_gym_config_path:
            print(f"  Config file: {args.evolving_gym_config_path}")
    else:
        # If no task specified, must manually specify paths
        if not args.evolving_gym_initial_program or not args.evolving_gym_evaluator_file:
            parser.error("Must specify --task or both --evolving-gym-initial-program and --evolving-gym-evaluator-file")
    
    # Set default values
    if args.rollout_stop is None:
        args.rollout_stop = []
    if args.rollout_stop_token_ids is None:
        args.rollout_stop_token_ids = []
    
    # Set default values for prompt optimization model (use code generation model if not specified)
    if args.prompt_opt_hf_checkpoint is None:
        args.prompt_opt_hf_checkpoint = args.hf_checkpoint
    if args.prompt_opt_sglang_base_url is None:
        args.prompt_opt_sglang_base_url = args.sglang_base_url
    if args.prompt_opt_sglang_router_ip is None:
        args.prompt_opt_sglang_router_ip = args.sglang_router_ip
    if args.prompt_opt_sglang_router_port is None:
        args.prompt_opt_sglang_router_port = args.sglang_router_port

    if args.sglang_base_url is not None and not args.openai_api_key:
        parser.error("--sglang-base-url requires --openai-api-key or OPENAI_API_KEY")

    if args.evolving_gym_exp_config:
        args.evolving_gym_exp_config = os.path.abspath(args.evolving_gym_exp_config)
        os.environ["OPENEVOLVE_EXP_CONFIG"] = args.evolving_gym_exp_config
        print(f"Using evolving gym experiment config: {args.evolving_gym_exp_config}")
    
    return args


def main():
    """Main function"""
    args = parse_args()

    # Match the OpenEvolve CLI behavior so evaluator subprocesses can import
    # `openevolve.*` when candidate programs run from isolated temp dirs.
    openevolve_root = os.path.dirname(os.path.abspath(__file__))
    if openevolve_root not in sys.path:
        sys.path.insert(0, openevolve_root)
    current_pythonpath = os.environ.get("PYTHONPATH")
    if not current_pythonpath:
        os.environ["PYTHONPATH"] = openevolve_root
    elif openevolve_root not in current_pythonpath.split(":"):
        os.environ["PYTHONPATH"] = f"{openevolve_root}:{current_pythonpath}"
    print(f"Using PYTHONPATH for evaluator subprocesses: {os.environ['PYTHONPATH']}")
    
    # Validate file paths
    if not os.path.exists(args.evolving_gym_initial_program):
        raise FileNotFoundError(f"Initial program file does not exist: {args.evolving_gym_initial_program}")
    if not os.path.exists(args.evolving_gym_evaluator_file):
        raise FileNotFoundError(f"Evaluator file does not exist: {args.evolving_gym_evaluator_file}")
    if args.task == "eplb":
        workload = os.path.join(os.path.dirname(args.evolving_gym_evaluator_file), "task_evaluator", "expert-load.json")
        if not os.path.isfile(workload):
            raise FileNotFoundError(
                "EPLB requires expert-load.json. Run: bash "
                "openevolve_adapted/examples/eplb/evaluators/task_evaluator/download_workload.sh"
            )
    
    if args.save_dir is not None:
        os.makedirs(args.save_dir, exist_ok=True)
    
    # Initialize Evolving Gym
    print("Initializing Evolving Gym...")
    gym = SingleTaskEvolvingGym(
        initial_program_path=args.evolving_gym_initial_program,
        evaluation_file=args.evolving_gym_evaluator_file,
        config_path=args.evolving_gym_config_path,
        config=None,
        max_concurrent_evaluations=args.evolving_gym_max_concurrent_evaluations,
        log_prompts=True,
        lazy_output_penalty_level=1,
        database_reinit_ratio=0.0,
        smallest_restart_step=0,
        largest_restart_step=None,
        add_historical_programs=0,
        reward_process_type=args.evolving_gym_reward_process_type,
        seed=args.evolving_gym_seed,
    )
    prepare_run_manifest(args, gym.config)
    write_run_status(args.save_dir, "running", 0)
    
    # Persist / resume program database under --save-dir.
    print("Initializing gym...")
    start_iteration = 0
    db_disk = None
    if args.save_dir and not getattr(args, "no_program_database_disk", False):
        db_disk = os.path.join(os.path.abspath(args.save_dir), "program_database")
        os.makedirs(db_disk, exist_ok=True)
        gym.database.config.db_path = db_disk
        print(f"Program database disk path (full metrics per program): {db_disk}")
        meta_path = os.path.join(db_disk, "metadata.json")
        if os.path.isfile(meta_path):
            try:
                gym.database.load(db_disk)
                n_prog = len(gym.database.programs)
                last_it = int(getattr(gym.database, "last_iteration", 0) or 0)
                if n_prog > 0 and last_it > 0:
                    # last_iteration is treated as completed count / last finished index marker;
                    # resume at that 0-based index so the next printed iteration is last_it+1.
                    start_iteration = min(last_it, int(args.num_iterations))
                    gym._initialized = True
                    print(
                        f"[RESUME] Loaded program_database: programs={n_prog}, "
                        f"last_iteration={last_it}, resume_from_iteration_index={start_iteration} "
                        f"(next displayed = {start_iteration + 1}/{args.num_iterations})"
                    )
                else:
                    print(
                        f"[RESUME] DB present but empty/fresh (programs={n_prog}, "
                        f"last_iteration={last_it}); starting from scratch"
                    )
            except Exception as e:
                write_run_status(args.save_dir, "failed", 0, type(e).__name__)
                raise RuntimeError(f"Failed to load existing program database: {db_disk}") from e

    # Run inference evolution
    write_run_status(args.save_dir, "running", start_iteration)
    try:
        if start_iteration > 0:
            gym.restore_search_state()
        if not getattr(gym, "_initialized", False):
            print("Initializing gym (executing initial evaluation)...")
            gym.initialize_sync()
        asyncio.run(
            inference_evolve(
                args=args,
                gym=gym,
                batch_size=args.batch_size,
                n_samples_per_prompt=args.n_samples_per_prompt,
                num_iterations=args.num_iterations,
                start_iteration=start_iteration,
            )
        )
    except BaseException as exc:
        write_run_status(args.save_dir, "failed", gym.database.last_iteration, type(exc).__name__)
        raise
    write_run_status(args.save_dir, "completed", args.num_iterations)
    
    print("\nInference evolution completed!")
    print(f"Final database size: {len(gym.database.programs)}")
    
    # Print best program information
    if gym.database.best_program_id:
        best_program = gym.database.programs.get(gym.database.best_program_id)
        if best_program:
            print(f"\nBest program ID: {best_program.id}")
            print(f"Best program metrics: {best_program.metrics}")
            if args.save_dir:
                # Save best program
                best_program_path = os.path.join(args.save_dir, "best_program.py")
                with open(best_program_path, "w") as f:
                    f.write(best_program.code)
                print(f"Saved best program to: {best_program_path}")
                
                # Save best program info
                best_info_path = os.path.join(args.save_dir, "best_program_info.json")
                best_info = {
                    "id": best_program.id,
                    "metrics": best_program.metrics,
                    "generation": best_program.generation,
                    "parent_id": best_program.parent_id,
                }
                with open(best_info_path, "w") as f:
                    json.dump(best_info, f, indent=2)
                print(f"Saved best program info to: {best_info_path}")


if __name__ == "__main__":
    main()
