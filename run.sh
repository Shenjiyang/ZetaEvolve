#!/usr/bin/env bash
# bash run.sh                         Local defaults with environment overrides
# bash run.sh <budget> [variant]      Fixed experiment budget and saved config
set -euo pipefail

usage() {
  echo "Usage: bash run.sh [local-8b|local-1.5b|api [variant]]"
  echo "Local runs require HF_CHECKPOINT. API runs require OPENAI_API_KEY, OPENAI_API_BASE and OPENAI_API_MODEL."
}

if [[ ${1:-} == --help || ${1:-} == -h ]]; then
  usage
  exit 0
fi
if (( $# > 2 )); then
  usage >&2
  exit 2
fi

ZETA_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${ZETA_ROOT}"
BUDGET="${1-local-8b}"
VARIANT="${2:-zetaevolve}"
TASK="${TASK:-circle_packing_modular}"
SEED="${SEED:-3407}"
PYTHON="${PYTHON:-python3}"
export PYTHONPATH="${ZETA_ROOT}/openevolve_adapted${PYTHONPATH:+:${PYTHONPATH}}"

case "${BUDGET}" in
  local-8b|local-1.5b)
    : "${HF_CHECKPOINT:?set HF_CHECKPOINT to the local model directory}"
    MODEL_ID="$(cd "${HF_CHECKPOINT}" && pwd)"
    if (( $# > 0 )); then export HF_CHECKPOINT="${MODEL_ID}"; fi
    MODEL_SOURCE=local
    ;;
  api)
    : "${OPENAI_API_KEY:?set OPENAI_API_KEY}"
    : "${OPENAI_API_BASE:?set OPENAI_API_BASE}"
    : "${OPENAI_API_MODEL:?set OPENAI_API_MODEL}"
    MODEL_ID="${OPENAI_API_MODEL}"
    MODEL_SOURCE="${OPENAI_API_BASE%/}"
    ;;
  *)
    usage >&2
    exit 2
    ;;
esac

if ! command -v "${PYTHON}" >/dev/null 2>&1; then
  echo "[run.sh] ERROR: python not found: ${PYTHON}" >&2
  exit 2
fi

MODEL_LABEL="$(printf '%s' "${MODEL_ID##*/}" | sed -E 's/[^A-Za-z0-9._-]+/_/g' | cut -c1-64)"
if (( $# == 0 )); then
  # Preserve the default output path so existing local runs can resume.
  MODEL_HASH="$(printf '%s' "${MODEL_ID}" | sha256sum | cut -c1-10)"
  SAVE_DIR="${SAVE_DIR:-${ZETA_ROOT}/save/sglang/${MODEL_LABEL:-model}-${MODEL_HASH}/${TASK}_s${SEED}}"
  EXP_CONFIG="${EXP_CONFIG:-${ZETA_ROOT}/openevolve_adapted/configs/paper/zetaevolve.yaml}"
  NUM_ITERATIONS="${NUM_ITERATIONS:-60}"
  BATCH_SIZE="${BATCH_SIZE:-32}"
  N_SAMPLES_PER_PROMPT="${N_SAMPLES_PER_PROMPT:-16}"
  mkdir -p "${SAVE_DIR}"
else
  MODEL_HASH="$(printf '%s\0%s' "${MODEL_SOURCE}" "${MODEL_ID}" | sha256sum | cut -c1-10)"
  MODEL_TAG="${MODEL_LABEL:-model}-${MODEL_HASH}"

  BASE_CONFIG="${ZETA_ROOT}/openevolve_adapted/configs/paper/${VARIANT}.yaml"
  if [[ ! -f "${BASE_CONFIG}" ]]; then
    echo "unknown variant: ${VARIANT}" >&2
    exit 2
  fi

  TAG="${VARIANT}"
  [[ -n "${RHO:-}" ]] && TAG="${TAG}_rho${RHO}"
  [[ -n "${K:-}" ]] && TAG="${TAG}_k${K}"
  [[ -n "${L:-}" ]] && TAG="${TAG}_L${L}"
  SAVE_DIR="${SAVE_DIR:-${ZETA_ROOT}/save/${BUDGET}/${MODEL_TAG}/${TASK}/${TAG}_s${SEED}}"
  mkdir -p "${SAVE_DIR}"

  EXP_CONFIG="${SAVE_DIR}/search_config.yaml"
  CONFIG_TMP="$(mktemp "${SAVE_DIR}/.search_config.XXXXXX")"
  trap 'rm -f -- "${CONFIG_TMP}"' EXIT
  cp "${BASE_CONFIG}" "${CONFIG_TMP}"
  if [[ -n "${RHO:-}" ]]; then
    sed -i -E "s/^search_rho_s:.*/search_rho_s: ${RHO}/; s/^search_rho_delta:.*/search_rho_delta: ${RHO}/" "${CONFIG_TMP}"
  fi
  if [[ -n "${K:-}" ]]; then
    sed -i -E "s/^search_decay_k:.*/search_decay_k: ${K}/" "${CONFIG_TMP}"
  fi
  if [[ -n "${L:-}" ]]; then
    sed -i -E "s/^prompt_history_window:.*/prompt_history_window: ${L}/" "${CONFIG_TMP}"
  fi
  if [[ -f "${SAVE_DIR}/program_database/metadata.json" && -f "${EXP_CONFIG}" ]] && ! cmp -s "${CONFIG_TMP}" "${EXP_CONFIG}"; then
    echo "search configuration differs from the existing run; use a fresh SAVE_DIR" >&2
    exit 2
  fi
  mv -- "${CONFIG_TMP}" "${EXP_CONFIG}"
  trap - EXIT

  export TASK SEED SAVE_DIR EXP_CONFIG PYTHON
  case "${BUDGET}" in
    local-8b)   export NUM_ITERATIONS=60 BATCH_SIZE=32 N_SAMPLES_PER_PROMPT=16 ;;
    local-1.5b) export NUM_ITERATIONS=100 BATCH_SIZE=32 N_SAMPLES_PER_PROMPT=16 ;;
    api)        NUM_ITERATIONS=100 BATCH_SIZE=1 N_SAMPLES_PER_PROMPT=1 ;;
  esac
fi

ROLLOUT_TEMPERATURE="${ROLLOUT_TEMPERATURE:-1.0}"
ROLLOUT_TOP_P="${ROLLOUT_TOP_P:-1.0}"
ROLLOUT_MAX_RESPONSE_LEN="${ROLLOUT_MAX_RESPONSE_LEN:-16384}"
if [[ "${BUDGET}" == api ]]; then
  MAX_CONCURRENT_EVALS="${MAX_CONCURRENT_EVALS:-4}"
  backend_args=(--sglang-base-url "${OPENAI_API_BASE}" --openai-model "${OPENAI_API_MODEL}")
else
  MAX_CONCURRENT_EVALS="${MAX_CONCURRENT_EVALS:-32}"
  SGLANG_HOST="${SGLANG_HOST:-127.0.0.1}"
  SGLANG_PORT="${SGLANG_PORT:-30000}"
  TP="${TP:-1}"
  SKIP_LAUNCH="${SKIP_LAUNCH:-0}"
  EXTRA_SGLANG_ARGS="${EXTRA_SGLANG_ARGS:-}"

  SGLANG_PID=""
  cleanup() {
    if [[ -n "${SGLANG_PID}" ]] && kill -0 "${SGLANG_PID}" 2>/dev/null; then
      echo "[run.sh] stopping SGLang pid=${SGLANG_PID}"
      kill "${SGLANG_PID}" 2>/dev/null || true
      wait "${SGLANG_PID}" 2>/dev/null || true
    fi
  }
  trap cleanup EXIT INT TERM

  wait_for_sglang() {
    local url="http://${SGLANG_HOST}:${SGLANG_PORT}/health"
    local i
    echo "[run.sh] waiting for SGLang at ${url}"
    for i in $(seq 1 180); do
      if curl -sf --max-time 2 "${url}" >/dev/null 2>&1; then
        echo "[run.sh] SGLang is up"
        return 0
      fi
      sleep 2
    done
    echo "[run.sh] ERROR: SGLang did not become healthy on ${SGLANG_HOST}:${SGLANG_PORT}" >&2
    return 1
  }

  if [[ "${SKIP_LAUNCH}" == "1" ]]; then
    echo "[run.sh] SKIP_LAUNCH=1, using existing SGLang on ${SGLANG_HOST}:${SGLANG_PORT}"
  else
    if ! "${PYTHON}" -c "import sglang" >/dev/null 2>&1; then
      echo "[run.sh] ERROR: sglang is not installed in ${PYTHON}. On an NVIDIA Linux box: pip install sglang" >&2
      exit 2
    fi
    echo "[run.sh] launching SGLang model=${HF_CHECKPOINT} port=${SGLANG_PORT} tp=${TP}"
    # Native /generate is what only_inference.py uses with --sglang-router-ip/port.
    # shellcheck disable=SC2086
    "${PYTHON}" -m sglang.launch_server \
      --model-path "${HF_CHECKPOINT}" \
      --host "${SGLANG_HOST}" \
      --port "${SGLANG_PORT}" \
      --tp-size "${TP}" \
      ${EXTRA_SGLANG_ARGS} \
      >"${SAVE_DIR}/sglang_server.log" 2>&1 &
    SGLANG_PID="$!"
  fi

  wait_for_sglang
  backend_args=(--hf-checkpoint "${HF_CHECKPOINT}" --sglang-router-ip "${SGLANG_HOST}" --sglang-router-port "${SGLANG_PORT}")
fi

echo "[run.sh] task=${TASK} seed=${SEED} iterations=${NUM_ITERATIONS}"
echo "[run.sh] save_dir=${SAVE_DIR}"
"${PYTHON}" "${ZETA_ROOT}/openevolve_adapted/only_inference.py" \
  --task "${TASK}" \
  "${backend_args[@]}" \
  --evolving-gym-exp-config "${EXP_CONFIG}" \
  --batch-size "${BATCH_SIZE}" \
  --n-samples-per-prompt "${N_SAMPLES_PER_PROMPT}" \
  --num-iterations "${NUM_ITERATIONS}" \
  --rollout-temperature "${ROLLOUT_TEMPERATURE}" \
  --rollout-top-p "${ROLLOUT_TOP_P}" \
  --rollout-max-response-len "${ROLLOUT_MAX_RESPONSE_LEN}" \
  --evolving-gym-max-concurrent-evaluations "${MAX_CONCURRENT_EVALS}" \
  --rollout-seed "${SEED}" \
  --evolving-gym-seed "${SEED}" \
  --save-dir "${SAVE_DIR}" \
  --save-interval 5
