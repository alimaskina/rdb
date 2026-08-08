#!/bin/bash
# Fix & eval rel-stack / rel-trial on a dedicated GPU (default: 1).
set -euo pipefail
cd "$(dirname "$0")"
source /home/alimaskina/rdb/.venv-relgnn/bin/activate
export PYTHONPATH=/home/alimaskina/rdb/RelGNN:/home/alimaskina/rdb/RelGNN/examples
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-1}"

LOG="fix_stack_trial_gpu${CUDA_VISIBLE_DEVICES}.log"
echo "GPU=$CUDA_VISIBLE_DEVICES log=$LOG"

run_one() {
  local script=$1 dataset=$2 task=$3
  echo "" | tee -a "$LOG"
  echo "=== $dataset / $task ($script) ===" | tee -a "$LOG"
  python "$script" --dataset "$dataset" --task "$task" --num_workers 0 2>&1 | tee -a "$LOG"
}

# rel-stack: v1 DB hash restored in RelGNN/relbench/datasets/hashes.json
# rel-trial: pinned stypes in pinned_stypes/rel-trial.stypes.json

run_one relgnn_task_node.py rel-stack user-engagement
run_one relgnn_task_node.py rel-stack post-votes
run_one relgnn_task_node.py rel-trial study-outcome
run_one relgnn_task_link_idgnn.py rel-stack user-post-comment
run_one relgnn_task_link_idgnn.py rel-trial condition-sponsor-run

echo "Done. See $LOG"
