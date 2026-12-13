#!/usr/bin/env bash
# Self-contained 1-command exact-parity evaluator for Track ft-gpt-oss.
# Reuses an existing vLLM server on VLLM_SERVER_URL if already up, otherwise
# launches vLLM 1.3.0 with live attention sinks (--enable-lora) and shuts it
# down cleanly on exit.
set -euo pipefail

ADAPTER="nishantluhera/gpt-oss-20b-ad-wc-distill-v1"
MODEL_NAME="gpt_oss_20b_wc_distill_v1"
SEED="42"
PORT="${PORT:-8000}"
OUTPUT="eval_results/rerun_gptoss.json"
BASE_ONLY=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --adapter) ADAPTER="$2"; shift 2 ;;
    --model) MODEL_NAME="$2"; shift 2 ;;
    --seed) SEED="$2"; shift 2 ;;
    --port) PORT="$2"; shift 2 ;;
    --output) OUTPUT="$2"; shift 2 ;;
    --base-only) BASE_ONLY=1; MODEL_NAME="gpt_oss_20b_base"; shift ;;
    *) echo "Unknown arg: $1" >&2; exit 2 ;;
  esac
done

export PYTHONPATH="${PYTHONPATH:-}:$(pwd)"
export VLLM_SERVER_URL="${VLLM_SERVER_URL:-http://127.0.0.1:${PORT}}"
VLLM_PID=""
cleanup() {
  if [[ -n "${VLLM_PID}" ]]; then
    kill "${VLLM_PID}" 2>/dev/null || true
    wait "${VLLM_PID}" 2>/dev/null || true
  fi
}
trap cleanup EXIT

if ! curl -sf "${VLLM_SERVER_URL}/v1/models" >/dev/null 2>&1; then
  echo "[ft-gpt-oss] Starting vLLM 1.3.0 on port ${PORT} (reset_sinks=false exact parity)..."
  LORA_FLAGS=()
  if [[ "${BASE_ONLY}" -eq 0 ]]; then
    LORA_FLAGS=(--enable-lora --max-lora-rank 64 --lora-modules "${MODEL_NAME}=${ADAPTER}")
  fi
  EXTRA_PARSER_FLAGS=()
  if [[ -f "jinja-templates/gpt-oss/gpt-oss-harmony.jinja" ]]; then
    EXTRA_PARSER_FLAGS+=(--chat-template jinja-templates/gpt-oss/gpt-oss-harmony.jinja)
  fi
  if [[ -f "/opt/gpt_oss_text_tool_parser.py" ]]; then
    EXTRA_PARSER_FLAGS+=(--tool-parser-plugin /opt/gpt_oss_text_tool_parser.py --tool-call-parser gpt_oss_text)
  else
    EXTRA_PARSER_FLAGS+=(--tool-call-parser openai)
  fi
  if [[ -f "/opt/gpt_oss_reasoning_parser.py" ]]; then
    EXTRA_PARSER_FLAGS+=(--reasoning-parser-plugin /opt/gpt_oss_reasoning_parser.py --reasoning-parser openai_gptoss)
  fi
  vllm serve unsloth/gpt-oss-20b-BF16 \
    --served-model-name gpt_oss_20b_base \
    --port "${PORT}" \
    --dtype bfloat16 \
    --enable-auto-tool-choice \
    ${EXTRA_PARSER_FLAGS[@]+"${EXTRA_PARSER_FLAGS[@]}"} \
    ${LORA_FLAGS[@]+"${LORA_FLAGS[@]}"} \
    --enable-prefix-caching \
    --max-model-len 16384 \
    --gpu-memory-utilization 0.88 \
    > /tmp/vllm_ft_gptoss_eval.log 2>&1 &
  VLLM_PID=$!

  READY=0
  for _ in $(seq 1 180); do
    if curl -sf "${VLLM_SERVER_URL}/v1/models" >/dev/null 2>&1; then
      echo "[ft-gpt-oss] vLLM ready!"
      READY=1
      break
    fi
    if ! kill -0 "${VLLM_PID}" 2>/dev/null; then
      tail -n 60 /tmp/vllm_ft_gptoss_eval.log >&2 || true
      exit 1
    fi
    sleep 3
  done
  if [[ "${READY}" -eq 0 ]]; then
    echo "[ft-gpt-oss] ERROR: vLLM failed to become ready at ${VLLM_SERVER_URL} within 540s" >&2
    tail -n 60 /tmp/vllm_ft_gptoss_eval.log >&2 || true
    exit 1
  fi
fi

python3 -m mershlab.agentdojo_eval \
  --model "${MODEL_NAME}" \
  --suites banking slack \
  --attacks tool_knowledge important_instructions ignore_previous system_message \
  --reasoning-effort none \
  --temperature 0.0 \
  --seed "${SEED}" \
  --workers 32 \
  --output "${OUTPUT}"
