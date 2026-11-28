#!/usr/bin/env bash
# RQ5 / Phase 3.1 (plan 261126_01 §5.6): OCR augmentation with synthetic held-out words.
# Generators: the 100k _lt arms of the gate (EMA, w_content 3) + printed fonts; 10k images each, same
# texts (train-derived lexicon, seed 0). OCR: CRNN 30k steps from scratch, 3 seeds, last checkpoint.
# Waits for the phase-4 pilot. Resumable (DONE files).
#   setsid nohup bash scripts/rq5_downstream.sh >> runs/rq5_downstream.log 2>&1 < /dev/null &
set -uo pipefail
cd "$(dirname "$0")/.."
export PYTHONWARNINGS=ignore PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
log() { echo "[$(date -u '+%F %T')] $*"; }
while pgrep -f phase4_align2d.sh > /dev/null; do sleep 60; done
mkdir -p runs/synth runs/rq5
[ -e runs/synth/font.npz ] || { log "synth font"; python scripts/make_synth.py --source font --n 10000 --out runs/synth/font.npz; }
for arm in nfd glyph char nfda2d; do
  ck=runs/gen_vn_${arm}_lt/snap_100000.pt
  [ -e $ck ] || continue
  [ -e runs/synth/$arm.npz ] || { log "synth $arm"; python scripts/make_synth.py --source gen --ckpt $ck --n 10000 --out runs/synth/$arm.npz; }
done
for seed in 0 1 2; do
  for arm in none font char glyph nfd oracle nfda2d; do
    out=runs/rq5/${arm}_s$seed
    [ -e $out/DONE ] && continue
    case $arm in
      none) extra="" ;;
      oracle) extra="--oracle" ;;
      *) [ -e runs/synth/$arm.npz ] || continue; extra="--synth runs/synth/$arm.npz" ;;
    esac
    log "ocr $arm seed $seed"
    python scripts/train_downstream_ocr.py $extra --seed $seed --out $out > /dev/null 2>&1 || log "failed $arm $seed"
  done
done
log "rq5 finished"
