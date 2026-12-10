#!/usr/bin/env bash
# Plan 261126_01 §5.9: score VATr++ retrained under protocol v1 (../VATr-pp/runs/protocol_v1_gan/last.pth, no selection)
# with the PartScribe pipeline, and use it as an RQ5 synthetic source. Waits for the retrain. Resumable.
#   setsid nohup bash scripts/vatr_protocol_eval.sh >> runs/vatr_protocol_eval.log 2>&1 < /dev/null &
set -uo pipefail
cd "$(dirname "$0")/.."
export PYTHONWARNINGS=ignore
CK=../VATr-pp/runs/protocol_v1_gan/last.pth; OCR=runs/eval_ocr_vn_local/best.pt; OUT=runs/eval/vatr_protocol_v1
log() { echo "[$(date -u '+%F %T')] $*"; }
while pgrep -f "bash .*protocol_v1_retrain.sh" > /dev/null; do sleep 120; done
grep -q "protocol v1 retrain finished" ../VATr-pp/runs/protocol_v1_retrain.log || { log "retrain did not finish"; exit 1; }
for s in 0 1 2; do
  d=$OUT/seed$s; mkdir -p $d
  [ -e $d/vatr.json ] || { log "eval seed $s"; python scripts/eval_holdout.py run --backend vatr --ckpt $CK --vae runs/vae_vn32/final.pt \
      --ocr $OCR --pairs --seed $s --out $d/vatr.json > $d/vatr.log 2>&1; }
  for arm in nfd glyph; do
    ref=$([ $s = 0 ] && echo runs/eval/gate_visual_100k/raw/$arm.json || echo runs/eval/gate_visual_100k/seed$s/raw/$arm.json)
    python scripts/eval_holdout.py compare $d/vatr.json $ref --metric pair_ok > $d/compare_vatr_vs_${arm}_pair_ok.json
  done
done
[ -e runs/synth/vatr.npz ] || { log "synth vatr"; python scripts/make_synth.py --source vatr --ckpt $CK --n 10000 --out runs/synth/vatr.npz; }
for seed in 0 1 2; do
  out=runs/rq5/vatr_s$seed
  [ -e $out/DONE ] && continue
  log "ocr vatr seed $seed"
  python scripts/train_downstream_ocr.py --synth runs/synth/vatr.npz --seed $seed --out $out > /dev/null 2>&1 || log "failed $out"
done
log "vatr protocol eval finished"
