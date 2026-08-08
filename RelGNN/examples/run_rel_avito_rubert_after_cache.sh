#!/usr/bin/env bash
# Run rel-avito ruBERT trainings after materialized_rubert cache is ready.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")" && pwd)"
cd "$ROOT"
PYTHON="${PYTHON:-$ROOT/../../.venv-relgnn/bin/python}"
EPOCHS="${EPOCHS:-10}"
MAX_STEPS="${MAX_STEPS:-2000}"
SEED="${SEED:-42}"
CACHE_DIR="${CACHE_DIR:-$HOME/.cache/relbench_examples/rel-avito/materialized_rubert}"
GLOVE_CACHE="${GLOVE_CACHE:-$HOME/.cache/relbench_examples/rel-avito/materialized}"
EXPECTED_FILES="$(ls -1 "$GLOVE_CACHE"/*.pt 2>/dev/null | wc -l)"

echo "Waiting for ruBERT cache ($CACHE_DIR) to have $EXPECTED_FILES tables ..."
while true; do
  have="$(ls -1 "$CACHE_DIR"/*.pt 2>/dev/null | wc -l)"
  echo "  materialized tables: $have / $EXPECTED_FILES"
  if [[ "$have" -ge "$EXPECTED_FILES" ]] && [[ "$EXPECTED_FILES" -gt 0 ]]; then
    break
  fi
  sleep 60
done
echo "ruBERT materialization complete."

pick_gpu() {
  nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits \
    | awk -F, '$2 > 30000 {print $1}' | tr -d ' ' | head -1
}

run_node() {
  local task="$1" gpu="$2"
  echo "=== rel-avito/$task [rubert] GPU=$gpu ==="
  CUDA_VISIBLE_DEVICES="$gpu" "$PYTHON" relgnn_train_node.py \
    --dataset rel-avito \
    --task "$task" \
    --text_embedder rubert \
    --epochs "$EPOCHS" \
    --max_steps_per_epoch "$MAX_STEPS" \
    --seed "$SEED" \
    --out-json "train_rel-avito_${task}_rubert_seed${SEED}.json"
}

run_link() {
  local gpu="$1"
  echo "=== rel-avito/user-ad-visit [rubert] GPU=$gpu (link) ==="
  CUDA_VISIBLE_DEVICES="$gpu" "$PYTHON" relgnn_train_link.py \
    --dataset rel-avito \
    --task user-ad-visit \
    --text_embedder rubert \
    --epochs "$EPOCHS" \
    --max_steps_per_epoch "$MAX_STEPS" \
    --seed "$SEED" \
    --out-json "train_rel-avito_user-ad-visit_rubert_seed${SEED}.json"
}

PIDS=()
for task in ad-ctr user-clicks user-visits; do
  gpu="$(pick_gpu)"
  run_node "$task" "$gpu" > "train_rel-avito_${task}_rubert_seed${SEED}.log" 2>&1 &
  PIDS+=($!)
  sleep 3
done

gpu="$(pick_gpu)"
run_link "$gpu" > "train_rel-avito_user-ad-visit_rubert_seed${SEED}.log" 2>&1 &
PIDS+=($!)

FAIL=0
for pid in "${PIDS[@]}"; do
  if ! wait "$pid"; then
    FAIL=1
  fi
done

"$PYTHON" - <<'PY' "$ROOT/rel_avito_embedder_compare.json" "$SEED"
import json
import sys
from pathlib import Path

out_path = Path(sys.argv[1])
seed = sys.argv[2]
rows = []
for path in sorted(Path(".").glob(f"train_rel-avito_*_seed{seed}.json")):
    data = json.loads(path.read_text())
    rows.append(
        {
            "dataset": data["dataset"],
            "task": data["task"],
            "text_embedder": data["text_embedder"],
            "tune_metric": data["tune_metric"],
            "test_metric": data["test_metric"],
            "val_metric": data["val_metric"],
        }
    )

by_task = {}
for row in rows:
    by_task.setdefault(row["task"], {})[row["text_embedder"]] = row

summary = []
for task, embedders in sorted(by_task.items()):
    glove = embedders.get("glove")
    rubert = embedders.get("rubert")
    if not glove or not rubert:
        continue
    metric = glove["tune_metric"]
    delta = rubert["test_metric"] - glove["test_metric"]
    higher = metric != "mae"
    better = "rubert" if (delta > 0 if higher else delta < 0) else "glove"
    summary.append(
        {
            "task": task,
            "metric": metric,
            "glove_test": glove["test_metric"],
            "rubert_test": rubert["test_metric"],
            "delta_rubert_minus_glove": delta,
            "winner": better,
        }
    )

payload = {"seed": seed, "runs": rows, "summary": summary}
out_path.write_text(json.dumps(payload, indent=2))
print(f"Wrote {out_path}")
print(json.dumps(summary, indent=2))
PY

if [[ "$FAIL" -ne 0 ]]; then
  echo "Some ruBERT training jobs failed" >&2
  exit 1
fi
