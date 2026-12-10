#!/usr/bin/env bash
# RQ5b (plan 261126_01 §5.7): synthetic images ADDED to a full real batch. Waits for rq5_downstream.sh. Resumable.
#   setsid nohup bash scripts/rq5_additive.sh >> runs/rq5_additive.log 2>&1 < /dev/null &
set -uo pipefail
cd "$(dirname "$0")/.."
export PYTHONWARNINGS=ignore
log() { echo "[$(date -u '+%F %T')] $*"; }
while pgrep -f rq5_downstream.sh > /dev/null; do sleep 60; done
for d in runs/rq5/*/; do [ -e $d/DONE ] && ! grep -q per_writer_heldout $d/final.json && python scripts/train_downstream_ocr.py --reeval --out $d > /dev/null 2>&1; done
for seed in 0 1 2; do
  for cfg in "nfd 0.2" "font 0.2" "glyph 0.2" "nfda2d 0.2" "nfd 0.1"; do
    set -- $cfg; arm=$1; p=$2
    out=runs/rq5/add${p#0.}_${arm}_s$seed
    [ -e $out/DONE ] && continue
    log "additive $arm p=$p seed $seed"
    python scripts/train_downstream_ocr.py --additive --p-syn $p --synth runs/synth/$arm.npz --seed $seed --out $out > /dev/null 2>&1 || log "failed $out"
  done
done
log "rq5 additive finished"
