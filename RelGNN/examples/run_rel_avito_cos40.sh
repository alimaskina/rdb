#!/usr/bin/env bash
# Retrain rel-avito with improved recipe: lower lr, cosine, 40 epochs, patience=10.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")" && pwd)"
cd "$ROOT"
PYTHON="${PYTHON:-$ROOT/../../.venv-relgnn/bin/python}"

EPOCHS="${EPOCHS:-40}"
PATIENCE="${PATIENCE:-10}"
MAX_STEPS="${MAX_STEPS:-2000}"
SEED="${SEED:-42}"
NODE_LR="${NODE_LR:-0.001}"
LINK_LR="${LINK_LR:-0.0005}"
CKPT_DIR="${CKPT_DIR:-checkpoints_train_cos40}"
TAG="${TAG:-lr001_cos40}"
LINK_TAG="${LINK_TAG:-lr0005_cos40}"
RESULTS_JSON="$ROOT/rel_avito_embedder_compare_${TAG}.json"

pick_gpu() {
  nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits \
    | sort -t, -k2 -nr | awk -F, '$2 > 30000 {print $1}' | tr -d ' ' | head -1
}

run_node() {
  local task="$1" embedder="$2" gpu="$3"
  local out="train_rel-avito_${task}_${embedder}_${TAG}_seed${SEED}.json"
  local log="train_rel-avito_${task}_${embedder}_${TAG}_seed${SEED}.log"
  echo "=== rel-avito/$task [$embedder] GPU=$gpu tag=$TAG ==="
  CUDA_VISIBLE_DEVICES="$gpu" "$PYTHON" relgnn_train_node.py \
    --dataset rel-avito \
    --task "$task" \
    --text_embedder "$embedder" \
    --lr "$NODE_LR" \
    --scheduler cosine \
    --patience "$PATIENCE" \
    --epochs "$EPOCHS" \
    --max_steps_per_epoch "$MAX_STEPS" \
    --seed "$SEED" \
    --checkpoint_dir "$CKPT_DIR" \
    --out-json "$out" > "$log" 2>&1
}

run_link() {
  local embedder="$1" gpu="$2"
  local out="train_rel-avito_user-ad-visit_${embedder}_${LINK_TAG}_seed${SEED}.json"
  local log="train_rel-avito_user-ad-visit_${embedder}_${LINK_TAG}_seed${SEED}.log"
  echo "=== rel-avito/user-ad-visit [$embedder] GPU=$gpu tag=$LINK_TAG ==="
  CUDA_VISIBLE_DEVICES="$gpu" "$PYTHON" relgnn_train_link.py \
    --dataset rel-avito \
    --task user-ad-visit \
    --text_embedder "$embedder" \
    --lr "$LINK_LR" \
    --scheduler cosine \
    --patience "$PATIENCE" \
    --epochs "$EPOCHS" \
    --max_steps_per_epoch "$MAX_STEPS" \
    --seed "$SEED" \
    --checkpoint_dir "$CKPT_DIR" \
    --out-json "$out" > "$log" 2>&1
}

PIDS=()
for embedder in glove rubert; do
  for task in ad-ctr user-clicks user-visits; do
    gpu="$(pick_gpu)"
    [[ -n "$gpu" ]] || { echo "No free GPU for $task/$embedder"; exit 1; }
    run_node "$task" "$embedder" "$gpu" &
    PIDS+=($!)
    sleep 3
  done
  gpu="$(pick_gpu)"
  [[ -n "$gpu" ]] || { echo "No free GPU for user-ad-visit/$embedder"; exit 1; }
  run_link "$embedder" "$gpu" &
  PIDS+=($!)
  sleep 3
done

FAIL=0
for pid in "${PIDS[@]}"; do
  if ! wait "$pid"; then
    FAIL=1
  fi
done

"$PYTHON" - <<PY "$RESULTS_JSON" "$SEED" "$TAG" "$LINK_TAG"
import json, sys
from pathlib import Path

out_path = Path(sys.argv[1])
seed = sys.argv[2]
tag = sys.argv[3]
link_tag = sys.argv[4]

rows = []
for path in sorted(Path(".").glob(f"train_rel-avito_*_seed{seed}.json")):
    if tag not in path.name and link_tag not in path.name:
        continue
    rows.append(json.loads(path.read_text()))

by_task = {}
for row in rows:
    by_task.setdefault(row["task"], {})[row["text_embedder"]] = row

paper = {
    "ad-ctr": ("mae", 0.037, False),
    "user-clicks": ("roc_auc", 0.6823, True),
    "user-visits": ("roc_auc", 0.6618, True),
    "user-ad-visit": ("link_prediction_map", 0.0394, True),
}

summary = []
for task, embedders in sorted(by_task.items()):
    glove = embedders.get("glove")
    rubert = embedders.get("rubert")
    if not glove or not rubert:
        continue
    metric = glove["tune_metric"]
    delta = rubert["test_metric"] - glove["test_metric"]
    higher = metric != "mae"
    winner = "rubert" if (delta > 0 if higher else delta < 0) else "tie"
    entry = {
        "task": task,
        "metric": metric,
        "glove_test": glove["test_metric"],
        "rubert_test": rubert["test_metric"],
        "delta_rubert_minus_glove": delta,
        "winner": winner,
    }
    if task in paper:
        _, paper_val, _ = paper[task]
        entry["paper_test"] = paper_val
        entry["glove_vs_paper"] = glove["test_metric"] - paper_val
        entry["rubert_vs_paper"] = rubert["test_metric"] - paper_val
    summary.append(entry)

payload = {
    "seed": seed,
    "recipe": {"node_lr": 0.001, "link_lr": 0.0005, "epochs": 40, "scheduler": "cosine", "patience": 10},
    "runs": rows,
    "summary": summary,
}
out_path.write_text(json.dumps(payload, indent=2))
print(f"Wrote {out_path}")
print(json.dumps(summary, indent=2))
PY

if [[ "$FAIL" -ne 0 ]]; then
  echo "Some jobs failed" >&2
  exit 1
fi
