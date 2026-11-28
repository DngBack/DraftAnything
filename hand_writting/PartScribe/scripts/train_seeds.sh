#!/usr/bin/env bash
# Phase 3.3: second training seed for the core comparison (nfd vs glyph, exact _lt recipe, 100k),
# then eval with sampling seeds 0-2, raw + EMA. Waits for the phase-4 pilot. Resumable.
#   setsid nohup bash scripts/train_seeds.sh >> runs/train_seeds.log 2>&1 < /dev/null &
set -uo pipefail
cd "$(dirname "$0")/.."
export PYTHONWARNINGS=ignore PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
STEPS=100000; OCR=runs/eval_ocr_vn_local/best.pt; OUT=runs/eval/train_seed1_100k
log() { echo "[$(date -u '+%F %T')] $*"; }
while pgrep -f phase4_align2d.sh > /dev/null; do sleep 60; done
for mode in nfd glyph; do
  run=runs/gen_vn_${mode}_lt_s1
  if [ ! -e $run/DONE ]; then
    mkdir -p $run; log "train $mode seed 1"
    python scripts/train_generator.py --dataset vn --vn-data data/vn --content $mode --vae runs/vae_vn32/final.pt \
      --out $run --steps $STEPS --rare-fraction 0.3 --seed 1 --resume >> $run/stdout.log 2>&1
  fi
  [ -e $run/DONE ] || { log "train $mode did not finish"; exit 1; }
  [ -e $run/snap_$STEPS.pt ] || cp $run/last.pt $run/snap_$STEPS.pt
  for s in 0 1 2; do for w in raw ema; do
    d=$OUT/seed$s/$w; mkdir -p $d
    [ -e $d/$mode.json ] && continue
    log "eval $mode sampling seed $s $w"
    python scripts/eval_holdout.py run --ckpt $run/snap_$STEPS.pt --vae runs/vae_vn32/final.pt --ocr $OCR \
      $([ $w = raw ] && echo --raw) --pairs --seed $s --out $d/$mode.json > $d/$mode.log 2>&1
  done; done
done
log "train seeds finished"
