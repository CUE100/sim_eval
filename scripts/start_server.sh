#!/usr/bin/env bash
set -euo pipefail

RUNS_DIR="${RUNS_DIR:-/app/runs}"
CKPT="${RUNS_DIR}/live.ckpt.json"
STATUS="${RUNS_DIR}/status.json"
OUT_LOG="${RUNS_DIR}/day3_run.jsonl.gz"
PORT="${PORT:-8080}"

mkdir -p "${RUNS_DIR}"

SIM_ARGS=(
  --scenario "${SIM_SCENARIO:-asymmetric}"
  --seed "${SIM_SEED:-42}"
  --agents "${SIM_AGENTS:-4}"
  --model "${SIM_MODEL:-gemini-3.1-flash-lite}"
  --min-interval "${SIM_MIN_INTERVAL:-10}"
  --max-actions "${SIM_MAX_ACTIONS:-0}"
  --max-runtime-hours "${SIM_MAX_RUNTIME_HOURS:-72}"
  --max-budget-usd "${SIM_MAX_BUDGET_USD:-5.00}"
  --retry-wait-s "${SIM_RETRY_WAIT_S:-60}"
  --max-consecutive-failures "${SIM_MAX_CONSECUTIVE_FAILURES:-0}"
  --rotate-every "${SIM_ROTATE_EVERY:-500}"
  --checkpoint "${CKPT}"
  --checkpoint-every "${SIM_CHECKPOINT_EVERY:-25}"
  --status-file "${STATUS}"
  --out "${OUT_LOG}"
  --headless
)

if [[ "${SIM_RESPAWN:-1}" == "1" ]]; then
  SIM_ARGS+=(--respawn-on-death)
fi
if [[ -n "${SIM_FALLBACK_MODELS:-}" ]]; then
  # shellcheck disable=SC2206
  SIM_ARGS+=(--fallback-models ${SIM_FALLBACK_MODELS})
fi
if [[ -n "${WEBHOOK_URL:-}" ]]; then
  SIM_ARGS+=(--webhook-url "${WEBHOOK_URL}")
fi
if [[ -f "${CKPT}" ]]; then
  echo "Resuming from checkpoint ${CKPT}"
  SIM_ARGS+=(--resume "${CKPT}")
fi

python3 -m city_eval.cli run "${SIM_ARGS[@]}" &
SIM_PID=$!

python3 -m city_eval.cli serve \
  --runs-dir "${RUNS_DIR}" \
  --status-file "${STATUS}" \
  --host 0.0.0.0 \
  --port "${PORT}" \
  --token "${DASHBOARD_TOKEN:-}" &
WEB_PID=$!

cleanup() {
  echo "Shutting down cleanly..."
  kill -INT "${SIM_PID}" 2>/dev/null || true
  kill -TERM "${WEB_PID}" 2>/dev/null || true
  wait "${SIM_PID}" 2>/dev/null || true
  wait "${WEB_PID}" 2>/dev/null || true
}
trap cleanup TERM INT

# Wait for the web server so dashboard stays reachable even if sim finishes or pauses.
wait "${WEB_PID}"
