#!/usr/bin/env bash
# Train rel-avito tasks with GloVe (baseline) and ruBERT, then summarize results.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")" && pwd)"
cd "$ROOT"
PYTHON="${PYTHON:-$ROOT/../../.venv-relgnn/bin/python}"
EPOCHS="${EPOCHS:-10}"
MAX_STEPS="${MAX_STEPS:-2000}"
SEED="${SEED:-42}"
RESULTS_JSON="$ROOT/rel_avito_embedder_compare.json"

TASKS=(ad-ctr user-clicks user-visits)
LINK_TASKS=(user-ad-visit)
EMBEDDERS=(glove rubert)

pick_gpu() {
  nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits \
    | sort -t, -k2 -nr | head -1 | cut -d, -f1 | tr -d ' '
}

run_node() {
  local task="$1" embedder="$2" gpu="$3"
  echo "=== rel-avito/$task [$embedder] GPU=$gpu ==="
  CUDA_VISIBLE_DEVICES="$gpu" "$PYTHON" relgnn_train_node.py \
    --dataset rel-avito \
    --task "$task" \
    --text_embedder "$embedder" \
    --epochs "$EPOCHS" \
    --max_steps_per_epoch "$MAX_STEPS" \
    --seed "$SEED" \
    --out-json "train_rel-avito_${task}_${embedder}_seed${SEED}.json"
}

run_link() {
  local task="$1" embedder="$2" gpu="$3"
  echo "=== rel-avito/$task [$embedder] GPU=$gpu (link) ==="
  CUDA_VISIBLE_DEVICES="$gpu" "$PYTHON" relgnn_train_link.py \
    --dataset rel-avito \
    --task "$task" \
    --text_embedder "$embedder" \
    --epochs "$EPOCHS" \
    --max_steps_per_epoch "$MAX_STEPS" \
    --seed "$SEED" \
    --out-json "train_rel-avito_${task}_${embedder}_seed${SEED}.json"
}

PIDS=()
for embedder in "${EMBEDDERS[@]}"; do
  for task in "${TASKS[@]}"; do
    gpu="$(pick_gpu)"
    run_node "$task" "$embedder" "$gpu" &
    PIDS+=($!)
    sleep 2
  done
  for task in "${LINK_TASKS[@]}"; do
    gpu="$(pick_gpu)"
    run_link "$task" "$embedder" "$gpu" &
    PIDS+=($!)
    sleep 2
  done
done

FAIL=0
for pid in "${PIDS[@]}"; do
  if ! wait "$pid"; then
    FAIL=1
  fi
done

"$PYTHON" - <<'PY' "$RESULTS_JSON" "$SEED"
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
  echo "Some training jobs failed" >&2
  exit 1
fi
