#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")" && pwd)"
cd "$ROOT"
PYTHON="${PYTHON:-$ROOT/../../.venv-relgnn/bin/python}"
OUT="train_rel-avito_user-ad-visit_glove_seed42.json"
LOG="train_rel-avito_user-ad-visit_glove_seed42.log"

if [[ -f "$OUT" ]]; then
  echo "Already have $OUT, skip"
  exit 0
fi

pick_gpu() {
  nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits \
    | sort -t, -k2 -nr | awk -F, '$2 > 40000 {print $1}' | tr -d ' ' | head -1
}

echo "Waiting for a free GPU (>40GB) for user-ad-visit [glove] ..."
while true; do
  gpu="$(pick_gpu || true)"
  if [[ -n "${gpu:-}" ]]; then
    break
  fi
  sleep 60
done

echo "Starting user-ad-visit [glove] on GPU $gpu"
CUDA_VISIBLE_DEVICES="$gpu" "$PYTHON" relgnn_train_link.py \
  --dataset rel-avito \
  --task user-ad-visit \
  --text_embedder glove \
  --epochs "${EPOCHS:-10}" \
  --max_steps_per_epoch "${MAX_STEPS:-2000}" \
  --seed "${SEED:-42}" \
  --out-json "$OUT" > "$LOG" 2>&1
