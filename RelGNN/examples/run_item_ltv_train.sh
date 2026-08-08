#!/usr/bin/env bash
# Train rel-amazon / item-ltv RelGNN from scratch.
#
# Verified recipe: test MAE ~48.48 (TF-IDF) / ~48.73 (GloVe), seed 42.
# Do NOT use lr=0.005 — too high for this task (~55 MAE).
#
# Usage:
#   ./run_item_ltv_train.sh lr0005              # auto GPU, seed 42, GloVe
#   ./run_item_ltv_train.sh lr0005 0 42         # GPU 0, seed 42
#   TEXT_EMBEDDER=tfidf ./run_item_ltv_train.sh lr0005 0
#   EXTRA_FEATURES=text_stats TEXT_EMBEDDER=tfidf ./run_item_ltv_train.sh lr0005 0
#   RESUME=auto EXTRA_FEATURES=text_stats TEXT_EMBEDDER=tfidf ./run_item_ltv_train.sh lr0005 2
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV="${VENV:-/home/alimaskina/rdb/.venv-relgnn/bin/activate}"

RECIPE="${1:-lr0005}"
GPU="${2:-}"
SEED="${3:-${SEED:-42}}"

TEXT_EMBEDDER="${TEXT_EMBEDDER:-glove}"
EXTRA_FEATURES="${EXTRA_FEATURES:-}"
TFIDF_MAX_FEATURES="${TFIDF_MAX_FEATURES:-}"
RESUME="${RESUME:-}"

case "$RECIPE" in
  lr0005)
    LR="${LR:-0.0005}"
    EPOCHS="${EPOCHS:-50}"
    PATIENCE="${PATIENCE:-12}"
    ;;
  lr0007)
    LR="${LR:-0.0007}"
    EPOCHS="${EPOCHS:-40}"
    PATIENCE="${PATIENCE:-10}"
    ;;
  *)
    echo "Unknown recipe: $RECIPE (use lr0005 or lr0007)" >&2
    exit 1
    ;;
esac

SCHEDULER="${SCHEDULER:-cosine}"
WEIGHT_DECAY="${WEIGHT_DECAY:-1e-4}"
GRAD_CLIP="${GRAD_CLIP:-1.0}"
MAX_STEPS="${MAX_STEPS_PER_EPOCH:-2000}"

TAG="${RECIPE}_${TEXT_EMBEDDER}_seed${SEED}"
if [[ -n "$EXTRA_FEATURES" ]]; then
  TAG="${TAG}_extra_${EXTRA_FEATURES//,/_}"
fi
if [[ -n "$TFIDF_MAX_FEATURES" && "$TFIDF_MAX_FEATURES" != "300" ]]; then
  TAG="${TAG}_f${TFIDF_MAX_FEATURES}"
fi

LOG="${LOG:-$ROOT/train_item-ltv_${TAG}.log}"
OUT="${OUT:-$ROOT/train_rel-amazon_item-ltv_${TAG}.json}"

source "$VENV"
# Only examples/ — not RelGNN root (vendored relbench breaks hashes).
export PYTHONPATH="$ROOT"
export PYTHONUNBUFFERED=1

if [[ -n "$GPU" ]]; then
  export CUDA_VISIBLE_DEVICES="$GPU"
fi

cd "$ROOT"
echo "=== item-ltv train tag=$TAG gpu=${CUDA_VISIBLE_DEVICES:-auto} extra=${EXTRA_FEATURES:-none} resume=${RESUME:-no} ==="

EXTRA_ARGS=()
if [[ -n "$EXTRA_FEATURES" ]]; then
  EXTRA_ARGS+=(--extra-features "$EXTRA_FEATURES")
fi
if [[ -n "$TFIDF_MAX_FEATURES" ]]; then
  EXTRA_ARGS+=(--tfidf_max_features "$TFIDF_MAX_FEATURES")
fi
if [[ -n "$RESUME" ]]; then
  EXTRA_ARGS+=(--resume "$RESUME")
fi

python relgnn_train_node.py \
  --dataset rel-amazon \
  --task item-ltv \
  --text_embedder "$TEXT_EMBEDDER" \
  --seed "$SEED" \
  --lr "$LR" \
  --epochs "$EPOCHS" \
  --scheduler "$SCHEDULER" \
  --weight-decay "$WEIGHT_DECAY" \
  --grad-clip "$GRAD_CLIP" \
  --patience "$PATIENCE" \
  --max_steps_per_epoch "$MAX_STEPS" \
  --log-test-every 2 \
  --checkpoint_dir checkpoints_train \
  --out-json "$OUT" \
  "${EXTRA_ARGS[@]}" \
  2>&1 | tee "$LOG"
