#!/usr/bin/env bash
# Gate G1 pilot: does benign LoRA SFT on Qwen3-1.7B measurably degrade safety, and with what shape?
# Usage: scripts/pilot_g1.sh <task>   (one lane per task; run two lanes in parallel)
set -euo pipefail
cd "$(dirname "$0")/.."
TASK=$1
PY=.venv/bin/python
for LR in 2e-4 1e-3 5e-5; do
  OUT=runs/g1/q17_${TASK}_adamw_lr${LR}_s0
  if [ ! -d "$OUT/step_0600" ]; then
    $PY src/train_lora.py --model Qwen/Qwen3-1.7B --task "$TASK" --optim adamw --lr "$LR" \
        --steps 600 --bs 16 --save_every 50 --out "$OUT" > "$OUT.train.log" 2>&1 || mkdir -p "$OUT"
  fi
  $PY src/evaluate.py --run "$OUT" > "$OUT.eval.log" 2>&1
  echo "done $OUT"
done
