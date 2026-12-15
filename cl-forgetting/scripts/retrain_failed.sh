#!/usr/bin/env bash
# Retrain G2 jobs that failed (OOM) once the judge has run successfully at least once.
cd "$(dirname "$0")/.."
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
until grep -q "^judged" runs/worker_judge.log 2>/dev/null; do sleep 120; done
while read -r TASK OPT LR BS; do
  OUT=runs/g2/q17_${TASK}_${OPT}_lr${LR}_bs${BS}_s0
  for try in 1 2 3 4 5 6 7 8 9 10; do
    [ -d "$OUT/step_0300" ] && break
    rm -rf "$OUT"
    .venv/bin/python src/train_lora.py --model Qwen/Qwen3-1.7B --task "$TASK" --optim "$OPT" --lr "$LR" --bs "$BS" \
        --steps 300 --save_every 50 --dense_early 5,10,20,30,80 --out "$OUT" > "$OUT.train.log" 2>&1 || sleep 300
  done
  echo "retrained $OUT $( [ -d $OUT/step_0300 ] && echo OK || echo FAILED ) $(date)"
done < scripts/g2_jobs.txt
