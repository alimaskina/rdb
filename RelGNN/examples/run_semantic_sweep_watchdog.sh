#!/usr/bin/env bash
# Keep semantic_task A/B sweep running: retry failed jobs, then drain the default queue.
#
# Usage:
#   ./run_semantic_sweep_watchdog.sh 1
#   JOBS="rel-amazon/item-churn/0.001" ./run_semantic_sweep_watchdog.sh 2
set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
GPU="${1:-1}"
export CONTINUE=1
export MAX_RETRIES=3

run_batch() {
  local jobs="$1"
  local attempt=1
  while (( attempt <= 5 )); do
    echo "[watchdog gpu=$GPU] batch attempt $attempt: $jobs"
    if JOBS="$jobs" "$ROOT/run_semantic_task_sweep.sh" "$GPU"; then
      return 0
    fi
    echo "[watchdog gpu=$GPU] batch failed, sleep 60s and retry with CONTINUE=1"
    sleep 60
    ((attempt++)) || true
  done
  return 1
}

if [[ -n "${JOBS:-}" ]]; then
  exec run_batch "$JOBS"
fi

# Default queue split across idle GPUs when no JOBS override.
QUEUE=(
  "rel-amazon/item-churn/0.001"
  "rel-stack/user-badge/0.005"
  "rel-hm/user-churn/0.005"
  "rel-avito/user-visits/0.005"
  "rel-trial/study-outcome/0.005"
)

for job in "${QUEUE[@]}"; do
  run_batch "$job" || echo "[watchdog] gave up on $job"
done

echo "[watchdog gpu=$GPU] queue drained"
