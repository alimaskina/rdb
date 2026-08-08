#!/usr/bin/env bash
# Watch rel-avito cos40 jobs: one training process per GPU, restart on failure.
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
declare -A RETRY_COUNT
declare -A GPU_LOCK  # gpu_idx -> pid until registered on GPU

# job_key -> "node|link task embedder lr tag out_json log"
JOBS=(
  "ad-ctr|glove|node|$NODE_LR|$TAG|train_rel-avito_ad-ctr_glove_${TAG}_seed${SEED}.json|train_rel-avito_ad-ctr_glove_${TAG}_seed${SEED}.log"
  "ad-ctr|rubert|node|$NODE_LR|$TAG|train_rel-avito_ad-ctr_rubert_${TAG}_seed${SEED}.json|train_rel-avito_ad-ctr_rubert_${TAG}_seed${SEED}.log"
  "user-clicks|glove|node|$NODE_LR|$TAG|train_rel-avito_user-clicks_glove_${TAG}_seed${SEED}.json|train_rel-avito_user-clicks_glove_${TAG}_seed${SEED}.log"
  "user-clicks|rubert|node|$NODE_LR|$TAG|train_rel-avito_user-clicks_rubert_${TAG}_seed${SEED}.json|train_rel-avito_user-clicks_rubert_${TAG}_seed${SEED}.log"
  "user-visits|glove|node|$NODE_LR|$TAG|train_rel-avito_user-visits_glove_${TAG}_seed${SEED}.json|train_rel-avito_user-visits_glove_${TAG}_seed${SEED}.log"
  "user-visits|rubert|node|$NODE_LR|$TAG|train_rel-avito_user-visits_rubert_${TAG}_seed${SEED}.json|train_rel-avito_user-visits_rubert_${TAG}_seed${SEED}.log"
  "user-ad-visit|glove|link|$LINK_LR|$LINK_TAG|train_rel-avito_user-ad-visit_glove_${LINK_TAG}_seed${SEED}.json|train_rel-avito_user-ad-visit_glove_${LINK_TAG}_seed${SEED}.log"
  "user-ad-visit|rubert|link|$LINK_LR|$LINK_TAG|train_rel-avito_user-ad-visit_rubert_${LINK_TAG}_seed${SEED}.json|train_rel-avito_user-ad-visit_rubert_${LINK_TAG}_seed${SEED}.log"
)

log() { echo "[$(date '+%H:%M:%S')] $*"; }

job_done() {
  [[ -f "$1" ]]
}

job_running() {
  local out_json="$1"
  pgrep -af "relgnn_train_(node|link).py" 2>/dev/null | grep -F "$out_json" | grep -v grep | grep -q .
}

job_failed() {
  local log_file="$1" out_json="$2"
  [[ -f "$log_file" ]] && grep -qE 'Traceback|OutOfMemoryError|RuntimeError: No training' "$log_file" && ! job_done "$out_json" && ! job_running "$out_json"
}

gpu_for_pid() {
  local pid="$1"
  nvidia-smi --query-compute-apps=gpu_uuid,pid --format=csv,noheader 2>/dev/null \
    | awk -F, -v p="$pid" '{gsub(/ /,"",$2); if($2==p) print $1}' | head -1
}

gpus_with_our_jobs() {
  pgrep -af "relgnn_train_(node|link).py.*rel-avito" | grep -oP '^\d+' | while read -r pid; do
    nvidia-smi --query-compute-apps=gpu_bus_id,pid --format=csv,noheader 2>/dev/null \
      | awk -F, -v p="$pid" '{gsub(/ /,"",$2); if($2==p) print $1}'
  done | sort -u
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
  echo $! > ".watch_${task}_${embedder}.pid"
  GPU_LOCK[$gpu]=$!
}

write_summary() {
  "$PYTHON" - <<'PY' "$ROOT/rel_avito_embedder_compare_${TAG}.json" "$SEED" "$TAG" "$LINK_TAG"
import json, sys
from pathlib import Path
out_path, seed, tag, link_tag = Path(sys.argv[1]), sys.argv[2], sys.argv[3], sys.argv[4]
rows = [json.loads(p.read_text()) for p in sorted(Path(".").glob(f"train_rel-avito_*_seed{seed}.json"))
        if tag in p.name or link_tag in p.name]
by_task = {}
for row in rows:
    by_task.setdefault(row["task"], {})[row["text_embedder"]] = row
paper = {"ad-ctr": 0.037, "user-clicks": 0.6823, "user-visits": 0.6618, "user-ad-visit": 0.0394}
summary = []
for task, embs in sorted(by_task.items()):
    g, r = embs.get("glove"), embs.get("rubert")
    if not g or not r: continue
    m = g["tune_metric"]
    d = r["test_metric"] - g["test_metric"]
    summary.append({"task": task, "metric": m, "glove_test": g["test_metric"], "rubert_test": r["test_metric"],
                    "delta": d, "paper": paper.get(task), "glove_vs_paper": g["test_metric"]-paper.get(task,0),
                    "rubert_vs_paper": r["test_metric"]-paper.get(task,0)})
Path(out_path).write_text(json.dumps({"runs": rows, "summary": summary}, indent=2))
print(json.dumps(summary, indent=2))
PY
}

log "Watchdog started (poll=${POLL_SEC}s, max ${MAX_RETRIES} retries/job)"

while true; do
  clear_stale_locks
  done_n=0
  pending=0
  running=0
  launched_this_round=0

  for spec in "${JOBS[@]}"; do
    IFS='|' read -r task embedder kind lr tag out_json log_file <<< "$spec"
    key="${task}/${embedder}"

    if job_done "$out_json"; then
      done_n=$((done_n + 1))
      continue
    fi

    if job_running "$out_json"; then
      running=$((running + 1))
      continue
    fi

    if job_failed "$log_file" "$out_json"; then
      if [[ "${RETRY_COUNT[$key]:-0}" -ge "$MAX_RETRIES" ]]; then
        log "GIVE UP $key after $MAX_RETRIES retries"
        continue
      fi
      log "FAILED $key (retry ${RETRY_COUNT[$key]:-0}/$MAX_RETRIES, waiting GPU)"
    fi

    pending=$((pending + 1))

    min_free=35000
    [[ "$kind" == "link" ]] && min_free=60000
    gpu="$(pick_gpu "$min_free" || true)"
    if [[ -z "$gpu" ]]; then
      log "WAIT $key (no free GPU)"
      continue
    fi

    RETRY_COUNT[$key]=$((${RETRY_COUNT[$key]:-0} + 1))
    launch_job "$task" "$embedder" "$kind" "$lr" "$tag" "$out_json" "$log_file" "$gpu"
    launched_this_round=1
    break  # one launch per poll cycle
  done

  done_n=0; running=0; pending=0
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

  log "status: done=$done_n/8 running=$running pending=$pending launched=$launched_this_round"
  [[ "$done_n" -eq 8 ]] && { log "All 8 jobs complete"; write_summary; exit 0; }
  sleep "$POLL_SEC"
done
