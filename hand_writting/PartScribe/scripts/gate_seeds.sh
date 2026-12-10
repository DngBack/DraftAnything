#!/bin/bash
# Robustness of the visual-archetype gate (plan 261126_01 §5.4): pair_ok of the 4 gate arms at 100k
# with extra sampling seeds (seed 0 = runs/eval/gate_visual_100k). Resumable: finished evals are skipped.
set -u
cd "$(dirname "$0")/.."
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=python; OCR=runs/eval_ocr_vn_local/best.pt; OUT=runs/eval/gate_visual_100k
for seed in 1 2; do
  for w in raw ema; do
    dst=$OUT/seed$seed/$w; mkdir -p $dst
    for arm in nfd char glyph nfdsum; do
      [ -e $dst/$arm.json ] && continue
      echo "[$(date -u '+%F %T')] seed $seed $w $arm"
      $PY scripts/eval_holdout.py run --ckpt runs/gen_vn_${arm}_lt/snap_100000.pt --vae runs/vae_vn32/final.pt \
        --ocr $OCR $([ $w = raw ] && echo --raw) --pairs --seed $seed --out $dst/$arm.json > $dst/$arm.log 2>&1
    done
  done
done
echo "[$(date -u '+%F %T')] seeds finished"
