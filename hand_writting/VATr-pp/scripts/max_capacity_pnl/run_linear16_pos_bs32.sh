#!/usr/bin/env bash
set -euo pipefail

script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
cd -- "$script_dir/../.."

run=runs/max_capacity_pnl_linear16_pos_bs32
trainer="$script_dir/train_vietnamese.py"
python=/home/giaphk/SpiS-GAN/.venv/bin/python
manifest=/home/giaphk/SpiS-GAN/data/VNOnDB_ViHTGen_HAT2023_PNL_v1.0/manifest.json
checkpoint=runs/max_capacity_261118/train/last.pth
glyphs=../artifacts/glyph_resolution_v4/V16/glyphs.pickle

for input in "$trainer" "$python" "$manifest" "$checkpoint" "$glyphs"; do
  if [[ ! -r "$input" ]]; then
    printf 'Missing or unreadable input: %s\n' "$input" >&2
    exit 1
  fi
done

mkdir -p "$run"
exec 9>"$run/.training.lock"
if ! flock -n 9; then
  printf 'Training is already running in %s\n' "$run" >&2
  exit 1
fi
if [[ -e "$run/train/last.pth" ]]; then
  printf 'A checkpoint already exists in %s/train\n' "$run" >&2
  exit 1
fi

nohup "$python" -u "$trainer" \
  --stage gan --manifest "$manifest" --finetune-from "$checkpoint" \
  --output "$run/train" --glyph-ablation "$glyphs" \
  --glyph-encoder linear --reset-glyph-projection --query-position \
  --num-examples 15 --hidden-dim 1024 --nheads 16 --dim-feedforward 4096 \
  --enc-layers 8 --dec-layers 8 --dropout 0.1 \
  --batch-size 32 --workers 8 --steps 200000 --gpu-memory-gb 45 \
  --encoder-lr 5e-6 --d-lr 1e-5 --writer-lr 2e-5 --lr 2e-5 \
  --ocr-weight 4.0 --writer-weight 0.1 \
  --hat-fraction 0.35 --rare-fraction 0.3 --text-sampler legacy \
  --seed 742 --freeze-ocr --tf32 --verify-frozen-state \
  --log-every 10 --save-every 1000 --eval-every 1000 \
  --benchmark-every 2500 --keep-checkpoints 3 --best-window 3 \
  --warmup-steps 1000 --cosine-floor 0.1 \
  --expanded-benchmark --uppercase-benchmark \
  >> "$run/train.log" 2>&1 < /dev/null &

printf 'PID %d\nLog %s/%s/train.log\n' "$!" "$PWD" "$run"
