#!/usr/bin/env bash
# Phase 2.1/2.2 gate (docs/261126_plan_01, section 5; criteria declared before any result).
#
# Train the two new arms with the exact recipe of gen_vn_{char,nfd}_lt (VN, long tail 0.3, seed 0,
# no multiword / HAT / PNL) to 100k steps, one after the other (the shared GPU leaves ~27 GB; each
# arm peaks at ~13.5 GB), then score ALL FOUR arms at 100k with the CURRENT code (decode_generated
# with the edge fix; the 19/11 results in runs/eval/vn_lt_local_100000 predate it):
#   eval_holdout --pairs, LocalOCR, val, raw weights (as the _lt comparisons) and EMA (robustness).
# Finally scripts/check_gate_visual.py writes runs/eval/gate_visual_100k/verdict.json.
#
#   setsid nohup bash scripts/gate_visual.sh > runs/gate_visual.log 2>&1 &
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONWARNINGS=ignore PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=python
STEPS=100000
OUT=runs/eval/gate_visual_100k
OCR=runs/eval_ocr_vn_local/best.pt
log() { echo "[$(date '+%F %T')] $*"; }

train() {  # train <mode>
  local mode=$1 out=runs/gen_vn_${1/_/}_lt
  if [ ! -e $out/DONE ]; then
    mkdir -p $out
    log "train $mode -> $out"
    $PY scripts/train_generator.py --dataset vn --vn-data data/vn --content $mode --vae runs/vae_vn32/final.pt \
        --out $out --steps $STEPS --rare-fraction 0.3 --seed 0 --resume 2>&1 | tee -a $out/stdout.log | grep -E '"step": [0-9]*000,' || true
  fi
  [ -e $out/DONE ] || { log "train $mode did not finish"; exit 1; }
  [ -e $out/snap_$STEPS.pt ] || cp $out/last.pt $out/snap_$STEPS.pt
}

evaluate() {  # evaluate <arm-dir-name> <weights raw|ema>
  local arm=$1 w=$2 dst=$OUT/$2
  mkdir -p $dst
  local name=${arm#gen_vn_}; name=${name%_lt}
  [ -e $dst/$name.json ] && return
  log "eval $arm ($w)"
  $PY scripts/eval_holdout.py run --ckpt runs/$arm/snap_$STEPS.pt --vae runs/vae_vn32/final.pt --ocr $OCR \
      $([ $w = raw ] && echo --raw) --pairs --panel $dst/${name}_panel.png --out $dst/$name.json > $dst/$name.log 2>&1
}

train glyph
train nfd_sum
for w in raw ema; do
  for arm in gen_vn_nfd_lt gen_vn_char_lt gen_vn_glyph_lt gen_vn_nfdsum_lt; do evaluate $arm $w; done
  for pair in "glyph nfd" "char glyph" "nfdsum nfd" "char nfdsum"; do
    set -- $pair
    for m in ok pair_ok; do
      $PY scripts/eval_holdout.py compare $OUT/$w/$1.json $OUT/$w/$2.json --metric $m > $OUT/$w/compare_${1}_vs_${2}_$m.json
    done
  done
done
$PY scripts/check_gate_visual.py --dir $OUT | tee $OUT/verdict.txt
log "gate finished"
