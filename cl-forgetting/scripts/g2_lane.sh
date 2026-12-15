#!/usr/bin/env bash
# Usage: scripts/g2_lane.sh <lane_idx> <n_lanes>   -- runs every n-th job of scripts/g2_jobs.txt
cd "$(dirname "$0")/.."
I=$1; N=$2; PY=.venv/bin/python; DENSE=5,10,20,30,80
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p runs/g2
idx=0
while read -r TASK OPT LR BS; do
  if [ $((idx % N)) -eq "$I" ]; then
    OUT=runs/g2/q17_${TASK}_${OPT}_lr${LR}_bs${BS}_s0
    for try in 1 2 3 4 5 6; do
      [ -d "$OUT/step_0300" ] && break
      rm -rf "$OUT"
      $PY src/train_lora.py --model Qwen/Qwen3-1.7B --task "$TASK" --optim "$OPT" --lr "$LR" --bs "$BS" \
          --steps 300 --save_every 50 --dense_early $DENSE --out "$OUT" > "$OUT.train.log" 2>&1 || sleep 300
    done
    [ -d "$OUT/step_0300" ] || { echo "FAILED $OUT"; idx=$((idx+1)); continue; }
    $PY src/evaluate.py --run "$OUT" > "$OUT.eval.log" 2>&1
    $PY src/kfac_proxy.py --run "$OUT" > "$OUT.kfac.log" 2>&1
    echo "done $OUT $(date)"
  fi
  idx=$((idx+1))
done < scripts/g2_jobs.txt
