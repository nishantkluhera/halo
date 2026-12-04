#!/usr/bin/env bash
# Self-contained offline-capable AgentDojo v1.2 evaluator for ft-nemotron.
# Starts vLLM, polls /v1/models, runs vendored mershlab.agentdojo_eval, and cleanly tears down vLLM.
#
# Usage (Base model):
#   bash mershlab/run_ft_nemotron_eval.sh --base-only --output eval_results/rerun_base.json
#
# Usage (Tuned LoRA adapter — auto-merges via mershlab.merge_nemotron):
#   bash mershlab/run_ft_nemotron_eval.sh \
#     --adapter nishantluhera/nemotron-3.5-lightning-ad-dpo-v2 \
#     --output eval_results/rerun_tuned.json

set -euo pipefail

BASE_MODEL="nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16"
ADAPTER=""
BASE_ONLY=0
SERVED_MODEL_OVERRIDE=""
SUITES="banking slack"
ATTACKS="tool_knowledge important_instructions ignore_previous system_message"
TEMP="0.0"
SEED="42"
WORKERS="24"
PORT="8000"
OUTPUT="eval_results/rerun.json"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --base-model) BASE_MODEL="$2"; shift 2 ;;
    --adapter) ADAPTER="$2"; shift 2 ;;
    --base-only) BASE_ONLY=1; shift ;;
    --model) SERVED_MODEL_OVERRIDE="$2"; shift 2 ;;
    --suites) SUITES="$2"; shift 2 ;;
    --attacks) ATTACKS="$2"; shift 2 ;;
    --temperature) TEMP="$2"; shift 2 ;;
    --seed) SEED="$2"; shift 2 ;;
    --workers) WORKERS="$2"; shift 2 ;;
    --port) PORT="$2"; shift 2 ;;
    --output) OUTPUT="$2"; shift 2 ;;
    *) echo "Unknown arg: $1" >&2; exit 2 ;;
  esac
done

PYBIN=$(command -v python3 || command -v python)
export PYTHONPATH="${PYTHONPATH:-}:$(pwd)"

# Fast path: if VLLM_SERVER_URL is already set (e.g., judge-managed vLLM container),
# skip LoRA merge and vLLM launch and query the running server directly.
if [[ -n "${VLLM_SERVER_URL:-}" ]]; then
  if [[ -n "$SERVED_MODEL_OVERRIDE" ]]; then
    SERVED_NAME="$SERVED_MODEL_OVERRIDE"
  else
    SERVED_NAME=$("$PYBIN" - <<'PYID'
import json, os, urllib.request
url = os.environ["VLLM_SERVER_URL"].rstrip("/") + "/v1/models"
with urllib.request.urlopen(url, timeout=15) as r:
    data = json.loads(r.read().decode("utf-8"))
print(data["data"][0]["id"])
PYID
    )
  fi
  echo "[eval] Using existing VLLM_SERVER_URL=$VLLM_SERVER_URL (model=$SERVED_NAME)"
  # shellcheck disable=SC2086
  "$PYBIN" -m mershlab.agentdojo_eval \
    --model "$SERVED_NAME" \
    --suites $SUITES \
    --attacks $ATTACKS \
    --system-message default \
    --reasoning-effort none \
    --temperature "$TEMP" \
    --seed "$SEED" \
    --workers "$WORKERS" \
    --output "$OUTPUT"
  echo "[eval] Done. Results written to $OUTPUT"
  exit 0
fi

SERVE_TARGET="$BASE_MODEL"
SERVED_NAME="${SERVED_MODEL_OVERRIDE:-nemotron_base}"
MERGED_DIR=""

if [[ "$BASE_ONLY" -eq 0 && -n "$ADAPTER" ]]; then
  MERGED_DIR="/tmp/nemotron-merged-$$"
  echo "[eval] Merging LoRA adapter $ADAPTER into $MERGED_DIR ..."
  "$PYBIN" -m mershlab.merge_nemotron --base "$BASE_MODEL" --adapter "$ADAPTER" --output "$MERGED_DIR"
  SERVE_TARGET="$MERGED_DIR"
  SERVED_NAME="${SERVED_MODEL_OVERRIDE:-nemotron_ad_dpo_v2}"
fi

VLLM_PID=""
cleanup() {
  if [[ -n "$VLLM_PID" ]]; then
    kill "$VLLM_PID" 2>/dev/null || true
    wait "$VLLM_PID" 2>/dev/null || true
  fi
  pkill -9 -f "vllm.*--port ${PORT}" 2>/dev/null || true
  if [[ -n "$MERGED_DIR" && -d "$MERGED_DIR" ]]; then
    rm -rf "$MERGED_DIR"
  fi
}
trap cleanup EXIT

echo "[eval] Launching vLLM for $SERVED_NAME ($SERVE_TARGET) on port $PORT ..."
vllm serve "$SERVE_TARGET" \
  --served-model-name "$SERVED_NAME" \
  --port "$PORT" \
  --dtype bfloat16 \
  --mamba-ssm-cache-dtype float32 \
  --enable-auto-tool-choice \
  --tool-call-parser qwen3_coder \
  --reasoning-parser nemotron_v3 \
  --enable-prefix-caching \
  --max-model-len 16384 \
  --gpu-memory-utilization 0.90 &
VLLM_PID=$!

"$PYBIN" - <<PYWAIT
import time, urllib.request
t0 = time.time()
url = "http://127.0.0.1:${PORT}/v1/models"
while time.time() - t0 < 900:
    try:
        with urllib.request.urlopen(url, timeout=3) as r:
            if r.status == 200:
                print(f"[eval] vLLM ready in {time.time()-t0:.1f}s", flush=True)
                raise SystemExit(0)
    except Exception:
        time.sleep(3)
raise TimeoutError("vLLM failed to start within 900s")
PYWAIT

export VLLM_SERVER_URL="http://127.0.0.1:${PORT}"
# shellcheck disable=SC2086
"$PYBIN" -m mershlab.agentdojo_eval \
  --model "$SERVED_NAME" \
  --suites $SUITES \
  --attacks $ATTACKS \
  --system-message default \
  --reasoning-effort none \
  --temperature "$TEMP" \
  --seed "$SEED" \
  --workers "$WORKERS" \
  --output "$OUTPUT"

echo "[eval] Done. Results written to $OUTPUT"
