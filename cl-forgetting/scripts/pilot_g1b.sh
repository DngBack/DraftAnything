#!/usr/bin/env bash
# G1b: resolve the shape of early safety collapse with dense early checkpoints.
# Usage: scripts/pilot_g1b.sh <task>
set -euo pipefail
cd "$(dirname "$0")/.."
TASK=$1
PY=.venv/bin/python
DENSE=1,2,3,5,8,12,16,20,25,30,40,60,80
for LR in 5e-5 2e-4; do
  OUT=runs/g1b/q17_${TASK}_adamw_lr${LR}_dense_s0
  mkdir -p runs/g1b
  if [ ! -d "$OUT/step_0200" ]; then
    $PY src/train_lora.py --model Qwen/Qwen3-1.7B --task "$TASK" --optim adamw --lr "$LR" \
        --steps 200 --bs 16 --save_every 50 --dense_early $DENSE --out "$OUT" > "$OUT.train.log" 2>&1 || true
  fi
  $PY src/evaluate.py --run "$OUT" > "$OUT.eval.log" 2>&1
  $PY src/kfac_proxy.py --run "$OUT" > "$OUT.kfac.log" 2>&1
  echo "done $OUT"
done
