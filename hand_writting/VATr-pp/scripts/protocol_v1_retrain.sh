#!/usr/bin/env bash
# Phase 2.3 (PartScribe plan 261126_01): VATr++ retrained under the PartScribe hold-out protocol v1.
# Same recipe as the Vietnamese long-tail run (English VATr++ G init, frozen OCR in the GAN, component
# text sampler, rare 0.3, HAT 0.35) but with files/vietnamese/manifest_protocol_v1.json: every image whose
# label contains a held-out character (either case) is removed from train and hat_ocr, for the OCR
# warm-up AND the GAN. Budget: OCR 20k + GAN 100k outer steps (~13 h at ~7.8k steps/h).
# Waits for PartScribe/scripts/train_seeds.sh (shared GPU). Resumable.
#   setsid nohup bash scripts/protocol_v1_retrain.sh >> runs/protocol_v1_retrain.log 2>&1 < /dev/null &
set -uo pipefail
cd "$(dirname "$0")/.."
export PYTHONWARNINGS=ignore
M=files/vietnamese/manifest_protocol_v1.json
OCR=runs/protocol_v1_ocr; GAN=runs/protocol_v1_gan
log() { echo "[$(date -u '+%F %T')] $*"; }
while pgrep -f train_seeds.sh > /dev/null; do sleep 120; done
if [ ! -e $OCR/best.pth ] || ! grep -q '"step": 20000' $OCR/metrics.jsonl 2>/dev/null; then
  log "ocr warm-up"
  python -u train_vietnamese.py --stage ocr --manifest $M --output $OCR --steps 20000 --batch-size 16 --workers 2 \
    $([ -e $OCR/last.pth ] && echo --resume $OCR/last.pth) >> $OCR.stdout.log 2>&1 || { log "ocr failed"; exit 1; }
fi
log "gan"
python -u train_vietnamese.py --stage gan --manifest $M --ocr-checkpoint $OCR/best.pth \
  $([ -e $GAN/last.pth ] && echo --resume $GAN/last.pth || echo --generator-checkpoint files/pretrained/vatrpp_english.safetensors) \
  --output $GAN --steps 100000 --text-sampler component --batch-size 8 --num-examples 15 --workers 2 \
  --lr 2e-05 --encoder-lr 5e-06 --d-lr 1e-05 --writer-lr 2e-05 --ocr-weight 4.0 --writer-weight 0.1 \
  --hat-fraction 0.35 --rare-fraction 0.3 --freeze-ocr --benchmark-every 5000 --eval-every 5000 --save-every 1000 \
  --log-every 200 --keep-checkpoints 2 --gpu-memory-gb 12 >> $GAN.stdout.log 2>&1 || { log "gan failed"; exit 1; }
log "protocol v1 retrain finished"
