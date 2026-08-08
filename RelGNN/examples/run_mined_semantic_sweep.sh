#!/usr/bin/env bash
# Baseline vs mining-driven semantic_task_mined (seed 42).
#
# Prerequisite:
#   python build_mined_semantic_specs.py --all --discover
#
# Usage:
#   ./run_mined_semantic_sweep.sh 5
#   JOBS="rel-amazon/user-churn/0.005 rel-hm/item-sales/0.001" ./run_mined_semantic_sweep.sh 5
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MINED_SPECS="$ROOT/mined_semantic_specs.json"

if [[ ! -s "$MINED_SPECS" ]]; then
  echo "Missing $MINED_SPECS — run: python build_mined_semantic_specs.py --all --discover"
  exit 1
fi

DEFAULT_JOBS=(
  "rel-amazon/user-churn/0.005"
  "rel-amazon/user-ltv/0.005"
  "rel-amazon/item-churn/0.001"
  "rel-hm/item-sales/0.001"
  "rel-stack/post-votes/0.005"
  "rel-stack/user-engagement/0.005"
)

export JOBS="${JOBS:-${DEFAULT_JOBS[*]}}"
export SUMMARY="${SUMMARY:-$ROOT/mined_semantic_sweep_summary.json}"
export CONTINUE=1
export MAX_RETRIES=3

# Transform jobs: only run semantic_task_mined (baseline json reused via CONTINUE if present)
run_mined_batch() {
  local gpu="$1"
  local -a job_arr=($JOBS)
  source "${VENV:-/home/alimaskina/rdb/.venv-relgnn/bin/activate}"
  export PYTHONPATH="$ROOT"
  cd "$ROOT"

  if [[ ! -s "$SUMMARY" ]]; then
    echo "[]" > "$SUMMARY"
  fi

  for job in "${job_arr[@]}"; do
    IFS=/ read -r dataset task lr <<< "$job"
    baseline_out="$ROOT/train_${dataset//-/_}_${task}_tfidf_seed42.json"
    if [[ ! -s "$baseline_out" ]]; then
      echo "=== baseline missing, training ${dataset}/${task} ==="
      CUDA_VISIBLE_DEVICES="$gpu" python relgnn_train_node.py \
        --dataset "$dataset" --task "$task" --text_embedder tfidf --seed 42 \
        --lr "$lr" --epochs "${EPOCHS:-12}" --scheduler "${SCHEDULER:-cosine}" \
        --weight-decay "${WEIGHT_DECAY:-1e-4}" --grad-clip "${GRAD_CLIP:-1.0}" \
        --patience "${PATIENCE:-4}" --max_steps_per_epoch "${MAX_STEPS_PER_EPOCH:-800}" \
        --log-test-every 2 --resume auto --checkpoint_dir checkpoints_train \
        --out-json "$baseline_out" \
        $([[ "$dataset" == "rel-hm" && "$task" == "item-sales" ]] && echo "--grad-clip 0")
    fi

    mined_out="$ROOT/train_${dataset//-/_}_${task}_tfidf_seed42_extra_semantic_task_mined.json"
    if [[ -s "$mined_out" ]]; then
      echo "Skip mined (done): $mined_out"
      continue
    fi

    grad_clip="${GRAD_CLIP:-1.0}"
    [[ "$dataset" == "rel-hm" && "$task" == "item-sales" ]] && grad_clip=0

    echo "=== ${dataset}/${task} semantic_task_mined gpu=$gpu lr=$lr ==="
    CUDA_VISIBLE_DEVICES="$gpu" python relgnn_train_node.py \
      --dataset "$dataset" --task "$task" --text_embedder tfidf --seed 42 \
      --lr "$lr" --epochs "${EPOCHS:-12}" --scheduler "${SCHEDULER:-cosine}" \
      --weight-decay "${WEIGHT_DECAY:-1e-4}" --grad-clip "$grad_clip" \
      --patience "${PATIENCE:-4}" --max_steps_per_epoch "${MAX_STEPS_PER_EPOCH:-800}" \
      --log-test-every 2 --resume auto --checkpoint_dir checkpoints_train \
      --extra-features semantic_task_mined \
      --out-json "$mined_out" \
      2>&1 | tee "$ROOT/train_mined_${dataset//-/_}_${task}_tfidf_seed42.log"

    python3 - <<PY
import json
from pathlib import Path
summary = Path("$SUMMARY")
rows = json.loads(summary.read_text())
for path in ("$baseline_out", "$mined_out"):
    payload = json.loads(Path(path).read_text())
    key = (payload["dataset"], payload["task"], tuple(payload.get("extra_features") or []))
    rows = [r for r in rows if (r["dataset"], r["task"], tuple(r.get("extra_features") or [])) != key]
    rows.append(payload)
summary.write_text(json.dumps(rows, indent=2))
print("Appended", path)
PY
  done

  python3 - <<'PY'
import json
from pathlib import Path
from collections import defaultdict
import os
summary = Path(os.environ["SUMMARY"])
rows = json.loads(summary.read_text())
by_key = defaultdict(dict)
for r in rows:
    key = (r["dataset"], r["task"])
    extra = tuple(r.get("extra_features") or [])
    if "semantic_task_mined" in extra:
        by_key[key]["mined"] = r
    elif not extra:
        by_key[key]["baseline"] = r
print("\n=== mined semantic sweep ===")
for (dataset, task), parts in sorted(by_key.items()):
    if "baseline" not in parts or "mined" not in parts:
        continue
    b, m = parts["baseline"], parts["mined"]
    bt, mt = b["test_metric"], m["test_metric"]
    higher = b["higher_is_better"]
    delta = mt - bt
    win = (delta > 0) if higher else (delta < 0)
    print(f"{dataset}/{task:16} baseline={bt:.4f}  +mined={mt:.4f}  Δ{delta:+.4f}  {'WIN' if win else 'loss'}")
PY
}

run_mined_batch "${1:-5}"
