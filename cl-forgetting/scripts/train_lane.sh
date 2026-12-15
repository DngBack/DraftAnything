#!/usr/bin/env bash
# Train-only lane over scripts/g2_jobs.txt (every n-th job). Usage: scripts/train_lane.sh <i> <n>
cd "$(dirname "$0")/.."
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
I=$1; N=$2; idx=0
mkdir -p runs/g2
while read -r TASK OPT LR BS; do
  if [ $((idx % N)) -eq "$I" ]; then
    OUT=runs/g2/q17_${TASK}_${OPT}_lr${LR}_bs${BS}_s0
    for try in 1 2 3 4 5 6; do
      [ -d "$OUT/step_0300" ] && break
      rm -rf "$OUT"
      .venv/bin/python src/train_lora.py --model Qwen/Qwen3-1.7B --task "$TASK" --optim "$OPT" --lr "$LR" --bs "$BS" \
          --steps 300 --save_every 50 --dense_early 5,10,20,30,80 --out "$OUT" > "$OUT.train.log" 2>&1 || sleep 120
    done
    echo "trained $OUT $( [ -d $OUT/step_0300 ] && echo OK || echo FAILED ) $(date)"
  fi
  idx=$((idx+1))
done < scripts/g2_jobs.txt
