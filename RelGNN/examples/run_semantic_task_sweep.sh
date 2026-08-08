#!/usr/bin/env bash
# Baseline vs semantic_task A/B on RelBench node tasks (our training, seed 42).
#
# Usage:
#   ./run_semantic_task_sweep.sh 1
#   JOBS="rel-stack/user-engagement rel-stack/post-votes" ./run_semantic_task_sweep.sh 2
#   CONTINUE=1 ./run_semantic_task_sweep.sh 1   # skip runs whose out-json already exists
#   MAX_RETRIES=3 ./run_semantic_task_sweep.sh 1
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV="${VENV:-/home/alimaskina/rdb/.venv-relgnn/bin/activate}"
GPU="${1:-1}"

# Default job list: dataset/task/lr (lr from past quick sweeps where known)
DEFAULT_JOBS=(
  "rel-amazon/user-churn/0.005"
  "rel-amazon/user-ltv/0.005"
  "rel-amazon/item-churn/0.001"
  "rel-stack/user-engagement/0.005"
  "rel-stack/post-votes/0.005"
  "rel-stack/user-badge/0.005"
  "rel-hm/item-sales/0.001"
  "rel-hm/user-churn/0.005"
  "rel-avito/user-visits/0.005"
  "rel-trial/study-outcome/0.005"
)

if [[ -n "${JOBS:-}" ]]; then
  # shellcheck disable=SC2206
  JOB_ARR=($JOBS)
else
  JOB_ARR=("${DEFAULT_JOBS[@]}")
fi

EPOCHS="${EPOCHS:-12}"
PATIENCE="${PATIENCE:-4}"
MAX_STEPS="${MAX_STEPS_PER_EPOCH:-800}"
SCHEDULER="${SCHEDULER:-cosine}"
WEIGHT_DECAY="${WEIGHT_DECAY:-1e-4}"
GRAD_CLIP="${GRAD_CLIP:-1.0}"
TEXT_EMBEDDER="${TEXT_EMBEDDER:-tfidf}"
SEED="${SEED:-42}"
CONTINUE="${CONTINUE:-}"
MAX_RETRIES="${MAX_RETRIES:-3}"

source "$VENV"
export PYTHONPATH="$ROOT"
export PYTHONUNBUFFERED=1
export CUDA_VISIBLE_DEVICES="$GPU"

cd "$ROOT"
SUMMARY="${SUMMARY:-$ROOT/semantic_task_sweep_summary.json}"
if [[ ! -s "$SUMMARY" ]]; then
  echo "[]" > "$SUMMARY"
fi

append_summary() {
  local out="$1"
  python3 - <<PY
import json
from pathlib import Path
summary = Path("$SUMMARY")
out = Path("$out")
rows = json.loads(summary.read_text())
payload = json.loads(out.read_text())
key = (payload["dataset"], payload["task"], tuple(payload.get("extra_features") or []))
rows = [r for r in rows if (r["dataset"], r["task"], tuple(r.get("extra_features") or [])) != key]
rows.append(payload)
summary.write_text(json.dumps(rows, indent=2))
print("Appended", payload["dataset"] + "/" + payload["task"], "extra=" + (",".join(payload.get("extra_features") or []) or "none"), flush=True)
PY
}

run_one() {
  local dataset="$1"
  local task="$2"
  local lr="$3"
  local extra="${4:-}"
  local tag="semtask_${dataset//-/_}_${task}_${TEXT_EMBEDDER}_seed${SEED}"
  if [[ -n "$extra" ]]; then
    tag="${tag}_extra_${extra}"
  fi
  local log="$ROOT/train_${tag}.log"
  local out="$ROOT/train_${dataset//-/_}_${task}_${TEXT_EMBEDDER}_seed${SEED}${extra:+_extra_${extra}}.json"

  if [[ -n "$CONTINUE" && -s "$out" ]]; then
    echo "Skip (done): ${dataset}/${task} extra=${extra:-none} -> $out"
    append_summary "$out" || true
    return 0
  fi

  echo ""
  echo "=== ${dataset}/${task} extra=${extra:-none} gpu=$GPU lr=$lr ==="

  local extra_args=()
  if [[ -n "$extra" ]]; then
    extra_args+=(--extra-features "$extra")
  fi

  local grad_clip="$GRAD_CLIP"
  if [[ "$dataset" == "rel-hm" && "$task" == "item-sales" ]]; then
    grad_clip=0
  fi

  if [[ -n "$extra" && "${MINING:-}" == "1" ]]; then
    echo "Mining correlations before semantic_task run..."
    python3 "$ROOT/mine_semantic_task_correlations.py" \
      --dataset "$dataset" --task "$task" --split train \
      --max-entities "${MINING_MAX_ENTITIES:-80000}" \
      --cache-dir "${CACHE_DIR:-$HOME/.cache/relbench_examples}" \
      ${MINING_DISCOVER:+--discover} \
      || echo "WARN: mining failed, continuing with current spec"
  fi

  local attempt=1
  while (( attempt <= MAX_RETRIES )); do
    echo "Attempt ${attempt}/${MAX_RETRIES} ..." | tee -a "$log"
    set +e
    python relgnn_train_node.py \
      --dataset "$dataset" \
      --task "$task" \
      --text_embedder "$TEXT_EMBEDDER" \
      --seed "$SEED" \
      --lr "$lr" \
      --epochs "$EPOCHS" \
      --scheduler "$SCHEDULER" \
      --weight-decay "$WEIGHT_DECAY" \
      --grad-clip "$grad_clip" \
      --patience "$PATIENCE" \
      --max_steps_per_epoch "$MAX_STEPS" \
      --log-test-every 2 \
      --resume auto \
      --checkpoint_dir checkpoints_train \
      --out-json "$out" \
      "${extra_args[@]}" \
      2>&1 | tee -a "$log"
    local rc=${PIPESTATUS[0]}
    set -e
    if [[ $rc -eq 0 && -s "$out" ]]; then
      append_summary "$out"
      return 0
    fi
    echo "FAILED rc=$rc (${dataset}/${task} extra=${extra:-none}), retry in 30s..." | tee -a "$log"
    sleep 30
    ((attempt++)) || true
  done
  echo "Gave up after ${MAX_RETRIES} attempts: ${dataset}/${task} extra=${extra:-none}" | tee -a "$log"
  return 1
}

FAILED_JOBS=()
for job in "${JOB_ARR[@]}"; do
  IFS=/ read -r dataset task lr <<< "$job"
  run_one "$dataset" "$task" "$lr" "" || FAILED_JOBS+=("${dataset}/${task}/baseline")
  run_one "$dataset" "$task" "$lr" "semantic_task" || FAILED_JOBS+=("${dataset}/${task}/semantic_task")
done

python3 - <<PY
import json
from pathlib import Path
from collections import defaultdict

rows = json.loads(Path("$SUMMARY").read_text())
by_key = defaultdict(dict)
for r in rows:
    key = (r["dataset"], r["task"])
    extra = tuple(r.get("extra_features") or [])
    by_key[key]["semantic_task" if extra else "baseline"] = r

print("\n=== semantic_task sweep (our baselines) ===")
for (dataset, task), parts in sorted(by_key.items()):
    if "baseline" not in parts or "semantic_task" not in parts:
        continue
    b, s = parts["baseline"], parts["semantic_task"]
    m = b["tune_metric"]
    bt, st = b["test_metric"], s["test_metric"]
    higher = b["higher_is_better"]
    delta = st - bt
    win = (delta > 0) if higher else (delta < 0)
    mark = "WIN" if win else "loss"
    print(f"{dataset}/{task:16} baseline={bt:.4f}  +sem_task={st:.4f}  Δ{delta:+.4f}  {mark}")
PY

if ((${#FAILED_JOBS[@]})); then
  echo "Failed jobs (${#FAILED_JOBS[@]}): ${FAILED_JOBS[*]}"
  exit 1
fi

echo "Done. Summary: $SUMMARY"
