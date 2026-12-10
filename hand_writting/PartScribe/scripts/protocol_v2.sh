#!/usr/bin/env bash
# Plan 261126_01 §5.8: generalisation to a second hold-out set (protocol v2). nfd and glyph with the exact _lt
# recipe, 100k, then eval_holdout (3 sampling seeds, raw + EMA) and paired compare, all under PARTSCRIBE_PROTOCOL=v2.
# Waits for the VATr++ protocol retrain (shared GPU). Resumable.
#   setsid nohup bash scripts/protocol_v2.sh >> runs/protocol_v2.log 2>&1 < /dev/null &
set -uo pipefail
cd "$(dirname "$0")/.."
export PYTHONWARNINGS=ignore PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PARTSCRIBE_PROTOCOL=v2
STEPS=100000; OCR=runs/eval_ocr_vn_local/best.pt; OUT=runs/eval/protocol_v2_100k
log() { echo "[$(date -u '+%F %T')] $*"; }
while pgrep -f "train_seeds.sh|protocol_v1_retrain.sh" > /dev/null; do sleep 120; done
for mode in nfd glyph; do
  run=runs/gen_vn_${mode}_v2p
  if [ ! -e $run/DONE ]; then
    mkdir -p $run; log "train $mode (protocol v2)"
    python scripts/train_generator.py --dataset vn --vn-data data/vn --content $mode --vae runs/vae_vn32/final.pt \
      --out $run --steps $STEPS --rare-fraction 0.3 --seed 0 --resume >> $run/stdout.log 2>&1
  fi
  [ -e $run/DONE ] || { log "train $mode did not finish"; exit 1; }
  [ -e $run/snap_$STEPS.pt ] || cp $run/last.pt $run/snap_$STEPS.pt
done
for s in 0 1 2; do for w in raw ema; do
  d=$OUT/seed$s/$w; mkdir -p $d
  for mode in nfd glyph; do
    [ -e $d/$mode.json ] && continue
    log "eval $mode seed $s $w"
    python scripts/eval_holdout.py run --ckpt runs/gen_vn_${mode}_v2p/snap_$STEPS.pt --vae runs/vae_vn32/final.pt --ocr $OCR \
      $([ $w = raw ] && echo --raw) --pairs --seed $s --out $d/$mode.json > $d/$mode.log 2>&1
  done
  python scripts/eval_holdout.py compare $d/glyph.json $d/nfd.json --metric pair_ok > $d/compare_glyph_vs_nfd_pair_ok.json
done; done
log "protocol v2 finished"
