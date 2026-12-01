#!/usr/bin/env bash
set -euo pipefail

MODEL_ID="${1:?usage: gate_model.sh <model-id> [port]}"
PORT="${2:-8000}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BENCH_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
MODELS_DIR="${MODELS_DIR:-$BENCH_DIR/configs/models}"
DOCUMENTS="${DOCUMENTS:-1000}"
LOG="${LOG:-/tmp/vllm-${MODEL_ID}.log}"
MAX_WAIT="${MAX_WAIT:-3600}"

SPEC_YAML="$MODELS_DIR/$MODEL_ID.yaml"
if [ ! -f "$SPEC_YAML" ]; then
  echo "no model spec at $SPEC_YAML" >&2
  exit 2
fi

readarray -t SPEC < <(python - "$SPEC_YAML" <<'PY'
import sys, yaml
spec = yaml.safe_load(open(sys.argv[1]))
print(spec["repo"])
print(spec["revision"])
for arg in spec["engine"]["args"]:
    print(arg)
PY
)
REPO="${SPEC[0]:-}"
REVISION="${SPEC[1]:-}"
ARGS=("${SPEC[@]:2}")

if [ -z "$REPO" ] || [ -z "$REVISION" ]; then
  echo "could not parse repo/revision from $SPEC_YAML" >&2
  exit 2
fi
if [ "$REVISION" = "TODO_PIN_SHA" ]; then
  echo "model $MODEL_ID is not pinned; fill revision first" >&2
  exit 2
fi

echo "== gate0: $MODEL_ID"
embed-bench gate0 --model "$MODEL_ID" --models-dir "$MODELS_DIR"

echo "== serving $REPO @ $REVISION on :$PORT (log: $LOG)"
nohup vllm serve "$REPO" --revision "$REVISION" --port "$PORT" "${ARGS[@]}" > "$LOG" 2>&1 &
SERVER_PID=$!
teardown() {
  kill "$SERVER_PID" 2>/dev/null || true
  pkill -f "vllm serve $REPO" 2>/dev/null || true
}
trap teardown EXIT

for _ in $(seq 1 "$MAX_WAIT"); do
  if curl -sf --max-time 2 "http://127.0.0.1:$PORT/health" > /dev/null; then
    break
  fi
  if ! kill -0 "$SERVER_PID" 2>/dev/null; then
    echo "vllm exited before becoming healthy; last log lines:" >&2
    tail -30 "$LOG" >&2
    exit 1
  fi
  sleep 1
done
if ! curl -sf --max-time 2 "http://127.0.0.1:$PORT/health" > /dev/null; then
  echo "vllm did not become healthy within ${MAX_WAIT}s" >&2
  exit 1
fi

set +e
embed-bench gate1 --model "$MODEL_ID" --models-dir "$MODELS_DIR" --base-url "http://127.0.0.1:$PORT" --documents "$DOCUMENTS"
STATUS=$?
set -e

teardown
trap - EXIT

if command -v nvidia-smi > /dev/null; then
  while [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)" -ge 2000 ]; do
    sleep 3
  done
fi

exit "$STATUS"
