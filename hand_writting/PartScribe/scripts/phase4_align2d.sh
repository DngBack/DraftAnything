#!/usr/bin/env bash
# Phase 4.1 pilot (plan 261126_01 §5.5, criteria declared before training): nfd + align2d with the exact
# gen_vn_nfd_lt recipe to 100k, then eval raw + EMA and compare with nfd (runs/eval/gate_visual_100k).
# Waits for scripts/gate_seeds.sh (shared GPU). Resumable.
#   setsid nohup bash scripts/phase4_align2d.sh >> runs/phase4_align2d.log 2>&1 &
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONWARNINGS=ignore PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=python; STEPS=100000; OCR=runs/eval_ocr_vn_local/best.pt
GATE=runs/eval/gate_visual_100k; OUT=runs/eval/phase4_align2d_100k; RUN=runs/gen_vn_nfda2d_lt
log() { echo "[$(date -u '+%F %T')] $*"; }
while pgrep -f gate_seeds.sh > /dev/null; do sleep 60; done
if [ ! -e $RUN/DONE ]; then
  mkdir -p $RUN; log "train nfd+align2d -> $RUN"
  $PY scripts/train_generator.py --dataset vn --vn-data data/vn --content nfd --align2d 1 --vae runs/vae_vn32/final.pt \
      --out $RUN --steps $STEPS --rare-fraction 0.3 --seed 0 --resume 2>&1 | tee -a $RUN/stdout.log | grep -E '"step": [0-9]*0000,' || true
fi
[ -e $RUN/DONE ] || { log "train did not finish"; exit 1; }
[ -e $RUN/snap_$STEPS.pt ] || cp $RUN/last.pt $RUN/snap_$STEPS.pt
for w in raw ema; do
  mkdir -p $OUT/$w
  if [ ! -e $OUT/$w/nfda2d.json ]; then
    log "eval ($w)"
    $PY scripts/eval_holdout.py run --ckpt $RUN/snap_$STEPS.pt --vae runs/vae_vn32/final.pt --ocr $OCR \
        $([ $w = raw ] && echo --raw) --pairs --panel $OUT/$w/nfda2d_panel.png --out $OUT/$w/nfda2d.json > $OUT/$w/nfda2d.log 2>&1
  fi
  for m in ok pair_ok; do
    $PY scripts/eval_holdout.py compare $GATE/$w/nfd.json $OUT/$w/nfda2d.json --metric $m > $OUT/$w/compare_nfd_vs_nfda2d_$m.json
  done
done
log "phase4 align2d finished"
