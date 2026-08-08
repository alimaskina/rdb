#!/usr/bin/env bash
# Sweep strong Russian embedders vs GloVe baseline (cos40 recipe).
# Embedders: user2-small, user2-base, frida (see text_embedder.py RU_EMBEDDER_REGISTRY).
set -euo pipefail

ROOT="$(cd "$(dirname "$0")" && pwd)"
cd "$ROOT"
PYTHON="${PYTHON:-$ROOT/../../.venv-relgnn/bin/python}"

EPOCHS=40
PATIENCE=10
MAX_STEPS=2000
SEED=42
NODE_LR=0.001
LINK_LR=0.0005
CKPT_DIR=checkpoints_train_cos40
TAG=lr001_cos40
LINK_TAG=lr0005_cos40
POLL_SEC=60
MAX_RETRIES=5
EMBEDDERS=(user2-small user2-base frida)
NODE_TASKS=(ad-ctr user-clicks user-visits)

declare -A RETRY_COUNT
declare -A GPU_LOCK

JOBS=()
for embedder in "${EMBEDDERS[@]}"; do
  for task in "${NODE_TASKS[@]}"; do
    out="train_rel-avito_${task}_${embedder}_${TAG}_seed${SEED}.json"
    logf="train_rel-avito_${task}_${embedder}_${TAG}_seed${SEED}.log"
    JOBS+=("${task}|${embedder}|node|${NODE_LR}|${TAG}|${out}|${logf}")
  done
  out="train_rel-avito_user-ad-visit_${embedder}_${LINK_TAG}_seed${SEED}.json"
  logf="train_rel-avito_user-ad-visit_${embedder}_${LINK_TAG}_seed${SEED}.log"
  JOBS+=("user-ad-visit|${embedder}|link|${LINK_LR}|${LINK_TAG}|${out}|${logf}")
done

TOTAL_JOBS=${#JOBS[@]}

log() { echo "[$(date '+%H:%M:%S')] $*"; }

job_done() { [[ -f "$1" ]]; }

job_running() {
  local out_json="$1"
  pgrep -af "relgnn_train_(node|link).py" 2>/dev/null | grep -F "$out_json" | grep -v grep | grep -q .
}

job_failed() {
  local log_file="$1" out_json="$2"
  [[ -f "$log_file" ]] && grep -qE 'Traceback|OutOfMemoryError|RuntimeError: No training' "$log_file" \
    && ! job_done "$out_json" && ! job_running "$out_json"
}

clear_stale_locks() {
  local idx pid
  for idx in "${!GPU_LOCK[@]}"; do
    pid="${GPU_LOCK[$idx]}"
    if ! kill -0 "$pid" 2>/dev/null; then
      unset "GPU_LOCK[$idx]"
      continue
    fi
    nprocs=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader -i "$idx" 2>/dev/null | grep -c . || true)
    [[ "$nprocs" -gt 0 ]] && unset "GPU_LOCK[$idx]"
  done
}

pick_gpu() {
  local min_free="${1:-35000}"
  local idx free nprocs
  while IFS=, read -r idx free; do
    idx="${idx// /}"
    free="${free// /}"
    [[ "$free" -ge "$min_free" ]] || continue
    [[ -n "${GPU_LOCK[$idx]:-}" ]] && continue
    nprocs=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader -i "$idx" 2>/dev/null | grep -c . || true)
    [[ "$nprocs" -eq 0 ]] || continue
    echo "$idx"
    return 0
  done < <(nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits | sort -t, -k2 -nr)
  return 1
}

launch_job() {
  local task="$1" embedder="$2" kind="$3" lr="$4" tag="$5" out_json="$6" log_file="$7" gpu="$8"
  local key="${task}/${embedder}"
  log "START $key on GPU $gpu (retry ${RETRY_COUNT[$key]:-0})"
  if [[ "$kind" == "node" ]]; then
    CUDA_VISIBLE_DEVICES="$gpu" "$PYTHON" relgnn_train_node.py \
      --dataset rel-avito --task "$task" --text_embedder "$embedder" \
      --lr "$lr" --scheduler cosine --patience "$PATIENCE" \
      --epochs "$EPOCHS" --max_steps_per_epoch "$MAX_STEPS" --seed "$SEED" \
      --checkpoint_dir "$CKPT_DIR" --resume auto \
      --out-json "$out_json" >> "$log_file" 2>&1 &
  else
    CUDA_VISIBLE_DEVICES="$gpu" "$PYTHON" relgnn_train_link.py \
      --dataset rel-avito --task "$task" --text_embedder "$embedder" \
      --lr "$lr" --scheduler cosine --patience "$PATIENCE" \
      --epochs "$EPOCHS" --max_steps_per_epoch "$MAX_STEPS" --seed "$SEED" \
      --checkpoint_dir "$CKPT_DIR" \
      --out-json "$out_json" >> "$log_file" 2>&1 &
  fi
  echo $! > ".watch_ru_${task}_${embedder}.pid"
  GPU_LOCK[$gpu]=$!
}

write_summary() {
  "$PYTHON" - <<'PY' "$ROOT/rel_avito_ru_embedder_compare_cos40.json" "$SEED" "$TAG" "$LINK_TAG"
import json, sys
from pathlib import Path

out_path = Path(sys.argv[1])
seed, tag, link_tag = sys.argv[2], sys.argv[3], sys.argv[4]
root = out_path.parent

def load_run(path):
    return json.loads(path.read_text())

glove_rows = {}
for p in root.glob(f"train_rel-avito_*_glove_*_seed{seed}.json"):
    if tag not in p.name and link_tag not in p.name:
        continue
    row = load_run(p)
    glove_rows[row["task"]] = row

ru_embedders = ["user2-small", "user2-base", "frida", "rubert"]
ru_rows = []
for emb in ru_embedders:
    for p in sorted(root.glob(f"train_rel-avito_*_{emb}_*_seed{seed}.json")):
        if tag not in p.name and link_tag not in p.name:
            continue
        ru_rows.append(load_run(p))

paper = {
    "ad-ctr": ("mae", 0.037, False),
    "user-clicks": ("roc_auc", 0.6823, True),
    "user-visits": ("roc_auc", 0.6618, True),
    "user-ad-visit": ("link_prediction_map", 0.0394, True),
}

by_task_emb = {}
for row in ru_rows:
    by_task_emb.setdefault(row["task"], {})[row["text_embedder"]] = row

summary = []
for task in sorted(paper):
    metric, paper_val, higher = paper[task]
    entry = {"task": task, "metric": metric, "paper": paper_val}
    g = glove_rows.get(task)
    if g:
        entry["glove_test"] = g["test_metric"]
        entry["glove_vs_paper"] = g["test_metric"] - paper_val
    embs = by_task_emb.get(task, {})
    best_emb = None
    best_val = None
    for emb, row in embs.items():
        val = row["test_metric"]
        entry[f"{emb}_test"] = val
        entry[f"{emb}_vs_glove"] = (val - g["test_metric"]) if g else None
        entry[f"{emb}_vs_paper"] = val - paper_val
        if best_val is None:
            best_emb, best_val = emb, val
        elif higher and val > best_val:
            best_emb, best_val = emb, val
        elif not higher and val < best_val:
            best_emb, best_val = emb, val
    entry["best_ru_embedder"] = best_emb
    entry["best_ru_test"] = best_val
    if g and best_val is not None:
        delta = best_val - g["test_metric"]
        entry["best_ru_beats_glove"] = (delta > 0) if higher else (delta < 0)
    summary.append(entry)

payload = {
    "seed": seed,
    "recipe": {"node_lr": 0.001, "link_lr": 0.0005, "epochs": 40, "scheduler": "cosine", "patience": 10},
    "ru_embedders": ru_embedders,
    "glove_baseline_runs": list(glove_rows.values()),
    "ru_runs": ru_rows,
    "summary": summary,
}
out_path.write_text(json.dumps(payload, indent=2))
print(json.dumps(summary, indent=2))
PY
}

log "RU sweep watchdog started (${TOTAL_JOBS} jobs, poll=${POLL_SEC}s)"

while true; do
  clear_stale_locks
  launched_this_round=0

  for spec in "${JOBS[@]}"; do
    IFS='|' read -r task embedder kind lr tag out_json log_file <<< "$spec"
    key="${task}/${embedder}"

    if job_done "$out_json"; then
      continue
    fi

    if job_running "$out_json"; then
      continue
    fi

    if job_failed "$log_file" "$out_json"; then
      if [[ "${RETRY_COUNT[$key]:-0}" -ge "$MAX_RETRIES" ]]; then
        log "GIVE UP $key after $MAX_RETRIES retries"
        continue
      fi
      log "FAILED $key (retry ${RETRY_COUNT[$key]:-0}/$MAX_RETRIES, waiting GPU)"
    fi

    min_free=35000
    [[ "$kind" == "link" ]] && min_free=65000
    [[ "$embedder" == "frida" ]] && min_free=$((min_free + 5000))
    gpu="$(pick_gpu "$min_free" || true)"
    if [[ -z "$gpu" ]]; then
      continue
    fi

    RETRY_COUNT[$key]=$((${RETRY_COUNT[$key]:-0} + 1))
    launch_job "$task" "$embedder" "$kind" "$lr" "$tag" "$out_json" "$log_file" "$gpu"
    launched_this_round=1
    break
  done

  done_n=0
  running=0
  pending=0
  for spec in "${JOBS[@]}"; do
    IFS='|' read -r task embedder kind lr tag out_json log_file <<< "$spec"
    if job_done "$out_json"; then
      done_n=$((done_n + 1))
    elif job_running "$out_json"; then
      running=$((running + 1))
    else
      pending=$((pending + 1))
    fi
  done

  log "status: done=$done_n/$TOTAL_JOBS running=$running pending=$pending launched=$launched_this_round"
  [[ "$done_n" -eq "$TOTAL_JOBS" ]] && { log "All jobs complete"; write_summary; exit 0; }
  sleep "$POLL_SEC"
done
