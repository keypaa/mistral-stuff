#!/usr/bin/env bash
set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BENCH_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
MODELS_DIR="${MODELS_DIR:-$BENCH_DIR/configs/models}"
RESULTS_DIR="${RESULTS_DIR:-$BENCH_DIR/results}"
RUNS_ROOT="${RUNS_ROOT:-$BENCH_DIR}"
THROUGHPUT_CONFIG="${THROUGHPUT_CONFIG:-$BENCH_DIR/configs/runs/stage2-throughput-001.yaml}"
VLLM_PORT="${VLLM_PORT:-8000}"
GPU_MEM_UTIL="${GPU_MEM_UTIL:-0.5}"
MAX_WAIT="${MAX_WAIT:-3600}"
GATE1_DOCUMENTS="${GATE1_DOCUMENTS:-1000}"
FORCE="${FORCE:-0}"
DRY_RUN="${DRY_RUN:-0}"

usage() {
  echo "usage: run_all.sh [model-id ...]
env knobs:
  MODELS_DIR        (default $MODELS_DIR)
  RESULTS_DIR       (default $RESULTS_DIR)
  RUNS_ROOT         (default $RUNS_ROOT)
  THROUGHPUT_CONFIG (default $THROUGHPUT_CONFIG)
  VLLM_PORT              (default $VLLM_PORT)
  GPU_MEM_UTIL      (default $GPU_MEM_UTIL)
  MAX_WAIT          seconds to wait for the engine to become healthy (default $MAX_WAIT)
  GATE1_DOCUMENTS   (default $GATE1_DOCUMENTS)
  FORCE=1           re-run models whose status is already ALL_OK
  DRY_RUN=1         print the plan without executing anything" >&2
}

if [ ! -d "$MODELS_DIR" ]; then
  echo "models dir not found: $MODELS_DIR" >&2
  usage
  exit 2
fi
if [ ! -f "$THROUGHPUT_CONFIG" ]; then
  echo "throughput run config not found: $THROUGHPUT_CONFIG" >&2
  usage
  exit 2
fi
if [ "$DRY_RUN" != "1" ] && ! command -v embed-bench > /dev/null; then
  echo "embed-bench not on PATH (activate the venv first)" >&2
  exit 2
fi

mkdir -p "$RESULTS_DIR"

if [ "$#" -gt 0 ]; then
  MODELS=("$@")
else
  MODELS=()
  for yaml in "$MODELS_DIR"/*.yaml; do
    [ -e "$yaml" ] || continue
    MODELS+=("$(basename "$yaml" .yaml)")
  done
fi
if [ "${#MODELS[@]}" -eq 0 ]; then
  echo "no model yamls found in $MODELS_DIR" >&2
  exit 2
fi

gpu_free() {
  command -v nvidia-smi > /dev/null || return 0
  local used
  used="$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)"
  [ "${used:-0}" -lt 2000 ]
}

status_field() {
  local file="$1" key="$2"
  [ -f "$file" ] || return 1
  grep -m1 "^${key}=" "$file" | cut -d= -f2-
}

run_and_record() {
  local key="$1" status_file="$2" log="$3"
  shift 3
  if [ "$DRY_RUN" = "1" ]; then
    echo "DRY-RUN: $*  (log: $log)"
    return 0
  fi
  echo "  -> $key (log: $log)"
  if "$@" > "$log" 2>&1; then
    echo "$key=OK" >> "$status_file"
    return 0
  fi
  echo "$key=FAIL" >> "$status_file"
  return 1
}

teardown_server() {
  local repo="$1" pid="$2"
  [ -n "$pid" ] && kill "$pid" 2> /dev/null || true
  pkill -f "vllm serve $repo" 2> /dev/null || true
  if [ "$DRY_RUN" != "1" ]; then
    for _ in $(seq 1 60); do
      gpu_free && return 0
      sleep 3
    done
    echo "  ! GPU memory did not drain below 2000 MiB after teardown" >&2
  fi
}

OVERALL=0
for MODEL in "${MODELS[@]}"; do
  SPEC_YAML="$MODELS_DIR/$MODEL.yaml"
  STATUS_FILE="$RESULTS_DIR/$MODEL.status"
  MODEL_OK=1
  echo
  echo "=== $MODEL ==="

  if [ ! -f "$SPEC_YAML" ]; then
    echo "  ! no spec at $SPEC_YAML, skipping" >&2
    echo "SPEC=MISSING" >> "$STATUS_FILE"
    echo "FAILED" >> "$STATUS_FILE"
    OVERALL=1
    continue
  fi

  if [ "$FORCE" != "1" ] && grep -q "^ALL_OK$" "$STATUS_FILE" 2> /dev/null; then
    echo "  already ALL_OK, skipping (FORCE=1 to redo)"
    continue
  fi

  if [ "$DRY_RUN" != "1" ]; then
    : > "$STATUS_FILE"
  fi

  readarray -t SPEC < <(python - "$SPEC_YAML" <<'PY'
import sys, yaml
spec = yaml.safe_load(open(sys.argv[1]))
print(spec.get("repo", ""))
print(spec.get("revision", ""))
for arg in spec.get("engine", {}).get("args", []):
    print(arg)
PY
)
  REPO="${SPEC[0]:-}"
  REVISION="${SPEC[1]:-}"
  ARGS=("${SPEC[@]:2}")

  if [ -z "$REPO" ] || [ -z "$REVISION" ]; then
    echo "  ! could not parse repo/revision from $SPEC_YAML, skipping" >&2
    echo "SPEC=INVALID" >> "$STATUS_FILE"
    echo "FAILED" >> "$STATUS_FILE"
    OVERALL=1
    continue
  fi
  if [ "$REVISION" = "TODO_PIN_SHA" ]; then
    echo "  ! $MODEL is not pinned (TODO_PIN_SHA), skipping" >&2
    echo "SPEC=UNPINNED" >> "$STATUS_FILE"
    echo "FAILED" >> "$STATUS_FILE"
    OVERALL=1
    continue
  fi

  run_and_record GATE0 "$STATUS_FILE" "$RESULTS_DIR/$MODEL.gate0.log" \
    embed-bench gate0 --model "$MODEL" --models-dir "$MODELS_DIR" || {
    echo "GATE1=SKIPPED" >> "$STATUS_FILE"
    echo "THROUGHPUT=SKIPPED" >> "$STATUS_FILE"
    echo "FAILED" >> "$STATUS_FILE"
    OVERALL=1
    continue
  }

  if [ "$DRY_RUN" = "1" ]; then
    echo "DRY-RUN: nohup vllm serve $REPO --revision $REVISION --port $VLLM_PORT ${ARGS[*]} --gpu-memory-utilization $GPU_MEM_UTIL > $RESULTS_DIR/$MODEL.serve.log 2>&1 &"
    echo "DRY-RUN: wait for http://127.0.0.1:$VLLM_PORT/health (max ${MAX_WAIT}s)"
    echo "DRY-RUN: gate1 + throughput would follow; no status files written in dry-run mode"
    continue
  fi

  SERVE_LOG="$RESULTS_DIR/$MODEL.serve.log"
  nohup vllm serve "$REPO" --revision "$REVISION" --port "$VLLM_PORT" \
    "${ARGS[@]}" --gpu-memory-utilization "$GPU_MEM_UTIL" \
    > "$SERVE_LOG" 2>&1 &
  SERVER_PID=$!

  cleanup() {
    teardown_server "$REPO" "$SERVER_PID"
  }
  trap cleanup EXIT
  trap 'exit 143' TERM INT HUP

  HEALTHY=0
  for _ in $(seq 1 "$MAX_WAIT"); do
    if curl -sf --max-time 2 "http://127.0.0.1:$VLLM_PORT/health" > /dev/null 2>&1; then
      HEALTHY=1
      break
    fi
    if ! kill -0 "$SERVER_PID" 2> /dev/null; then
      break
    fi
    if grep -q "Engine core initialization failed" "$SERVE_LOG" 2> /dev/null; then
      break
    fi
    sleep 1
  done

  if [ "$HEALTHY" != "1" ]; then
    echo "  ! $REPO did not become healthy within ${MAX_WAIT}s; last log lines:" >&2
    tail -30 "$SERVE_LOG" >&2
    echo "SERVE=FAIL" >> "$STATUS_FILE"
    echo "GATE1=SKIPPED" >> "$STATUS_FILE"
    echo "THROUGHPUT=SKIPPED" >> "$STATUS_FILE"
    echo "FAILED" >> "$STATUS_FILE"
    OVERALL=1
    cleanup
    trap - EXIT
    continue
  fi
  echo "SERVE=OK" >> "$STATUS_FILE"

  run_and_record GATE1 "$STATUS_FILE" "$RESULTS_DIR/$MODEL.gate1.log" \
    embed-bench gate1 --model "$MODEL" --models-dir "$MODELS_DIR" \
      --base-url "http://127.0.0.1:$VLLM_PORT" --documents "$GATE1_DOCUMENTS" || {
    echo "THROUGHPUT=SKIPPED" >> "$STATUS_FILE"
    echo "FAILED" >> "$STATUS_FILE"
    OVERALL=1
    cleanup
    trap - EXIT
    continue
  }

  RUN_ID="stage2-$MODEL-$(date +%Y%m%dT%H%M%S)"
  run_and_record THROUGHPUT "$STATUS_FILE" "$RESULTS_DIR/$MODEL.throughput.log" \
    embed-bench throughput --run-config "$THROUGHPUT_CONFIG" --model "$MODEL" \
      --models-dir "$MODELS_DIR" --base-url "http://127.0.0.1:$VLLM_PORT" \
      --out-root "$RUNS_ROOT" --run-id "$RUN_ID" || {
    OVERALL=1
    MODEL_OK=0
  }

  cleanup
  trap - EXIT

  if [ "$MODEL_OK" -eq 1 ]; then
    echo "ALL_OK" >> "$STATUS_FILE"
  else
    echo "FAILED" >> "$STATUS_FILE"
  fi
done

echo
echo "================ summary ================"
printf "%-32s %-8s %-8s %-12s %-9s\n" MODEL GATE0 GATE1 THROUGHPUT RESULT
for MODEL in "${MODELS[@]}"; do
  STATUS_FILE="$RESULTS_DIR/$MODEL.status"
  if [ ! -f "$STATUS_FILE" ]; then
    printf "%-32s %-8s %-8s %-12s %-9s\n" "$MODEL" "-" "-" "-" "MISSING"
    continue
  fi
  RESULT="FAILED"
  grep -q "^ALL_OK$" "$STATUS_FILE" && RESULT="ALL_OK"
  printf "%-32s %-8s %-8s %-12s %-9s\n" "$MODEL" \
    "$(status_field "$STATUS_FILE" GATE0 || echo SKIP)" \
    "$(status_field "$STATUS_FILE" GATE1 || echo SKIP)" \
    "$(status_field "$STATUS_FILE" THROUGHPUT || echo SKIP)" \
    "$RESULT"
done
echo "========================================="
echo "status files: $RESULTS_DIR/*.status"
exit "$OVERALL"
