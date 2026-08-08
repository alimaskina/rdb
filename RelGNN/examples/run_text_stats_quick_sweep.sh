#!/usr/bin/env bash
# Quick baseline vs text_stats on rel-amazon node tasks (shared materialize cache).
#
# Usage:
#   ./run_text_stats_quick_sweep.sh 2              # GPU 2, all tasks
#   TASKS="user-churn item-churn" ./run_text_stats_quick_sweep.sh 3
#   TASKS="item-churn user-ltv" CONTINUE=1 ./run_text_stats_quick_sweep.sh 2
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV="${VENV:-/home/alimaskina/rdb/.venv-relgnn/bin/activate}"
GPU="${1:-2}"
TASKS=(${TASKS:-user-churn item-churn user-ltv})

# Fast recipe — enough to see if text_stats helps (~20–40 min/task).
EPOCHS="${EPOCHS:-12}"
PATIENCE="${PATIENCE:-4}"
MAX_STEPS="${MAX_STEPS_PER_EPOCH:-800}"
LR_DEFAULT="${LR:-0.005}"
LR_ITEM_CHURN="${LR_ITEM_CHURN:-0.001}"
SCHEDULER="${SCHEDULER:-cosine}"
WEIGHT_DECAY="${WEIGHT_DECAY:-1e-4}"
GRAD_CLIP="${GRAD_CLIP:-1.0}"
TEXT_EMBEDDER="${TEXT_EMBEDDER:-tfidf}"
SEED="${SEED:-42}"
RESUME="${RESUME:-}"
CONTINUE="${CONTINUE:-}"

task_lr() {
  case "$1" in
    item-churn) echo "$LR_ITEM_CHURN" ;;
    *) echo "$LR_DEFAULT" ;;
  esac
}

source "$VENV"
export PYTHONPATH="$ROOT"
export PYTHONUNBUFFERED=1
export CUDA_VISIBLE_DEVICES="$GPU"

cd "$ROOT"
SUMMARY="$ROOT/text_stats_quick_sweep_summary.json"
if [[ -z "$CONTINUE" || ! -s "$SUMMARY" ]]; then
  echo "[]" > "$SUMMARY"
fi

run_one() {
  local task="$1"
  local extra="$2"
  local lr
  lr="$(task_lr "$task")"
  local tag="quick_${task}_${TEXT_EMBEDDER}_seed${SEED}"
  if [[ -n "$extra" ]]; then
    tag="${tag}_extra_${extra}"
  fi
  local log="$ROOT/train_${tag}.log"
  local out="$ROOT/train_rel-amazon_${tag}.json"

  echo ""
  echo "=== $task extra=${extra:-none} gpu=$GPU lr=$lr ==="

  local extra_args=()
  if [[ -n "$extra" ]]; then
    extra_args+=(--extra-features "$extra")
  fi
  if [[ -n "$RESUME" ]]; then
    extra_args+=(--resume "$RESUME")
  fi

  python relgnn_train_node.py \
    --dataset rel-amazon \
    --task "$task" \
    --text_embedder "$TEXT_EMBEDDER" \
    --seed "$SEED" \
    --lr "$lr" \
    --epochs "$EPOCHS" \
    --scheduler "$SCHEDULER" \
    --weight-decay "$WEIGHT_DECAY" \
    --grad-clip "$GRAD_CLIP" \
    --patience "$PATIENCE" \
    --max_steps_per_epoch "$MAX_STEPS" \
    --log-test-every 2 \
    --checkpoint_dir checkpoints_train \
    --out-json "$out" \
    "${extra_args[@]}" \
    2>&1 | tee "$log"

  python3 - <<PY
import json
from pathlib import Path

summary = Path("$SUMMARY")
rows = json.loads(summary.read_text())
rows.append(json.loads(Path("$out").read_text()))
summary.write_text(json.dumps(rows, indent=2))
print(f"Appended result for $task extra=${extra:-none}", flush=True)
PY
}

for task in "${TASKS[@]}"; do
  run_one "$task" ""
  RESUME=""  # only resume first job if user set RESUME=auto
  run_one "$task" "text_stats"
done

python3 - <<PY
import json
from pathlib import Path

root = Path("$ROOT")
baseline = {
    ("rel-amazon", "user-churn"): ("roc_auc", 0.7071, True),
    ("rel-amazon", "item-churn"): ("roc_auc", 0.8157, True),
    ("rel-amazon", "user-ltv"): ("mae", 14.2933, False),
    ("rel-amazon", "item-ltv"): ("mae", 48.665, False),
}
rows = json.loads((root / "text_stats_quick_sweep_summary.json").read_text())
print("\n=== text_stats quick sweep ===")
for r in rows:
    key = (r["dataset"], r["task"])
    metric = r["tune_metric"]
    test = r["test_metric"]
    extra = r.get("extra_features") or []
    tag = "+text_stats" if extra else "baseline"
    ref = baseline.get(key)
    if ref:
        _, ref_val, higher = ref
        delta = test - ref_val
        if higher:
            better = "↑" if delta > 0 else "↓"
        else:
            better = "↓" if delta < 0 else "↑"
        print(f"{r['task']:12} {tag:12} test_{metric}={test:.4f}  (ref {ref_val:.4f}, Δ{delta:+.4f} {better})")
    else:
        print(f"{r['task']:12} {tag:12} test_{metric}={test:.4f}")
PY

echo "Done. Summary: $SUMMARY"
