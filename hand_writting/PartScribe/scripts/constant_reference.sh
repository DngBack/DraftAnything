#!/usr/bin/env bash
# Plan 261126_01 §5.10b: CONSTANT public ViHTGen checkpoint scored as a REFERENCE (not protocol), val v1, 3 sampling seeds.
#   setsid nohup bash scripts/constant_reference.sh >> runs/constant_reference.log 2>&1 < /dev/null &
set -uo pipefail
cd "$(dirname "$0")/.."
export PYTHONWARNINGS=ignore
OUT=runs/eval/constant_reference
for s in 0 1 2; do
  [ -s $OUT/seed$s/constant.json ] && continue
  mkdir -p $OUT/seed$s; echo "[$(date -u '+%F %T')] constant seed $s"
  python scripts/eval_holdout.py run --backend constant --ckpt none --vae runs/vae_vn32/final.pt \
    --ocr runs/eval_ocr_vn_local/best.pt --pairs --seed $s --out $OUT/seed$s/constant.json > $OUT/seed$s/constant.log 2>&1 \
    || echo "failed seed $s"
done
echo "[$(date -u '+%F %T')] constant reference finished"
