#!/usr/bin/env bash
# E6 sweep: LatentVault on D2 (Pri-MedQA) with Qwen3-0.6B client and Qwen3.5-9B cloud, at most $MAXJ runs at once.
#   bash scripts/lv_e6_sweep.sh [seed]        logs -> runs/lv/d2/e6_K<K>_lam<lam>_s<seed>.log
set -u
cd "$(dirname "$0")/.."
SEED=${1:-0}
MAXJ=${MAXJ:-2}
CONFIGS=${CONFIGS:-"16:0.1 16:0.0 64:0.1 4:0.1 64:0.0 16:1.0 64:1.0 4:0.0 4:1.0"}
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
running() { ps -eo pid,args | awk '$2 ~ /python/ && /lv_d2_train.py/' | wc -l; }
for c in $CONFIGS; do
  K=${c%%:*}; LAM=${c##*:}
  out=reports/latentvault/e6_d2_Qwen3.5-9B_K${K}_lam${LAM}_s${SEED}.json
  [ -f "$out" ] && { echo "skip K=$K lam=$LAM (done)"; continue; }
  if ps -eo args | awk '$1 ~ /python/' | grep -q -- "lv_d2_train.py --K $K --lam $LAM "; then echo "skip K=$K lam=$LAM (running)"; continue; fi
  while [ "$(running)" -ge "$MAXJ" ]; do sleep 60; done
  echo "[$(date +%F' '%T)] start K=$K lam=$LAM seed=$SEED"
  setsid nohup .venv/bin/python scripts/lv_d2_train.py --K "$K" --lam "$LAM" --bs 4 --epochs 3 --gc --seed "$SEED" \
    > "runs/lv/d2/e6_K${K}_lam${LAM}_s${SEED}.log" 2>&1 < /dev/null &
  sleep 240  # let the job load its models before counting slots again (avoids a burst of loads)
done
wait
echo "[$(date +%F' '%T)] sweep seed=$SEED submitted"
