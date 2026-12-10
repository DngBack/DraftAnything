#!/usr/bin/env bash
# Sequential GPU queue for the shared H200 (avoids the OOMs of running several 7B fp32 jobs at once).
#   1. wait for the running Pri-DDXPlus training (python PID given as $1) to finish
#   2. replace the pipeline's full-test eval by a seeded 600-item eval (6 configs, ~23 s/item -> ~4 h)
#   3. NLICE: train + eval (600 items)      4. SLJA: train + eval (600 items; needs ~80 GB, runs alone)
set -u
cd "$(dirname "$0")/.."
TRAIN_PID=$1
log() { echo "[$(date +%F' '%T)] $*"; }
pypids() { ps -eo pid,args | awk -v pat="$1" '$2 ~ /python/ && index($0, pat) && !/--sample/ {print $1}'; }

while kill -0 "$TRAIN_PID" 2>/dev/null; do sleep 60; done
log "ddxplus training finished"
for i in $(seq 1 20); do p=$(pypids "lv_pr_eval.py --ds ddxplus"); [ -n "$p" ] && { kill $p; log "stopped full-test eval $p"; break; }; sleep 15; done
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
EVAL_ARGS="--ckpt best.pt --sample 600" bash scripts/lv_pr_pipeline.sh ddxplus eval
log "ddxplus eval done"
TRAIN_ARGS="--epochs 2 --eval_steps 2000 --dev_n 100" EVAL_ARGS="--ckpt best.pt --sample 600" \
  bash scripts/lv_pr_pipeline.sh nlice train eval
log "nlice done"
TRAIN_ARGS="--epochs 2 --eval_steps 1000 --dev_n 100" EVAL_ARGS="--ckpt best.pt --sample 600" \
  bash scripts/lv_pr_pipeline.sh slja train eval
log "slja done"
