#!/usr/bin/env bash
# Plan 261126_01 §5.10: fine-tune the real-only RQ5 OCR (runs/rq5/none_s*) with synthetic data, one fixed config. Resumable.
#   setsid nohup bash scripts/rq5_finetune.sh >> runs/rq5_finetune.log 2>&1 < /dev/null &
set -uo pipefail
cd "$(dirname "$0")/.."
export PYTHONWARNINGS=ignore
for src in nfd font; do for seed in 0 1 2; do
  out=runs/rq5/ft_${src}_s$seed
  [ -e $out/DONE ] && continue
  echo "[$(date -u '+%F %T')] ft $src seed $seed"
  python scripts/train_downstream_ocr.py --init runs/rq5/none_s$seed/last.pt --synth runs/synth/$src.npz --seed $seed \
      --steps 5000 --lr 1e-4 --eval-every 5000 --out $out > $out.log 2>&1 || echo "failed $out"
done; done
echo "[$(date -u '+%F %T')] rq5 finetune finished"
