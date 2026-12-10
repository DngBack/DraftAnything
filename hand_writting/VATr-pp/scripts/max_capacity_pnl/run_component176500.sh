#!/usr/bin/env bash
set -euo pipefail

script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
cd -- "$script_dir/../.."

resume_uppercase=false
if [[ ${1:-} == --resume-uppercase ]]; then
  resume_uppercase=true
  shift
fi

arm=${1:-pnl}
steps=${2:-1000}
quota_args=()
quota_suffix=
case "$arm" in
  pnl)
    manifest=/home/giaphk/SpiS-GAN/data/VNOnDB_ViHTGen_HAT2023_PNL_v1.0/manifest.json
    image_pct=${3:-50}
    query_pct=${4:-50}
    if [[ $# -gt 4 || ! "$image_pct" =~ ^(0|[1-9][0-9]?|100)$ || ! "$query_pct" =~ ^(0|[1-9][0-9]?)$ ]] ||
       (( query_pct > 65 )); then
      printf 'Use an image quota of 0–100%% and a query quota of 0–65%%.\n' >&2
      exit 2
    fi
    printf -v image_fraction '%d.%02d' "$((image_pct / 100))" "$((image_pct % 100))"
    printf -v query_fraction '%d.%02d' "$((query_pct / 100))" "$((query_pct % 100))"
    quota_args=(--pnl-sample-fraction "$image_fraction" --pnl-query-fraction "$query_fraction")
    quota_suffix="_img${image_pct}_query${query_pct}"
    ;;
  control)
    manifest=files/vietnamese/manifest.json
    if (( $# > 2 )); then
      printf 'The control arm uses the original data. Pass only the step count.\n' >&2
      exit 2
    fi
    ;;
  *)
    printf 'Usage: bash %s [--resume-uppercase] [pnl|control] [total_steps] [pnl_image_pct] [pnl_query_pct]\n' "${BASH_SOURCE[0]}" >&2
    exit 2
    ;;
esac
if [[ ! "$steps" =~ ^[1-9][0-9]*$ ]]; then
  printf 'total_steps must be a positive integer\n' >&2
  exit 2
fi

run="runs/component176500_${arm}_bs8${quota_suffix}_${steps}steps"
trainer="$script_dir/train_vietnamese.py"
python=/home/giaphk/SpiS-GAN/.venv/bin/python
if [[ $resume_uppercase == true ]]; then
  checkpoint="$run/train/last.pth"
  checkpoint_args=(--resume "$checkpoint" --uppercase-benchmark)
else
  checkpoint=runs/pretrained_longtail_v1/component/best.pth
  checkpoint_args=(--finetune-from "$checkpoint")
fi

for input in "$trainer" "$python" "$manifest" "$checkpoint"; do
  if [[ ! -r "$input" ]]; then
    printf 'Missing or unreadable input: %s\n' "$input" >&2
    exit 1
  fi
done

mkdir -p "$run"
exec 9>>"$run/.training.lock"
if ! flock -n 9; then
  printf 'Training is already running in %s\n' "$run" >&2
  exit 1
fi
if [[ $resume_uppercase == false && -e "$run/train/last.pth" ]]; then
  printf 'A checkpoint already exists in %s/train. Use --resume-uppercase to continue.\n' "$run" >&2
  exit 1
fi

nohup "$python" -u "$trainer" \
  --stage gan --manifest "$manifest" "${checkpoint_args[@]}" \
  --output "$run/train" --device cuda \
  --hidden-dim 512 --nheads 8 --dim-feedforward 512 \
  --enc-layers 3 --dec-layers 3 --dropout 0.1 \
  --glyph-encoder linear --legacy-generator-layout \
  --batch-size 8 --num-examples 15 --workers 2 --steps "$steps" \
  --gpu-memory-gb 12 --warmup-steps 0 --cosine-floor 1 \
  --encoder-lr 5e-6 --lr 2e-5 --d-lr 1e-5 --writer-lr 2e-5 \
  --freeze-ocr --ocr-weight 4.0 --writer-weight 0.1 \
  --gradient-balance --crop-discriminator \
  --text-sampler component --rare-fraction 0.3 --hat-fraction 0.35 "${quota_args[@]}" \
  --seed 742 --log-every 50 --save-every 250 --eval-every 250 \
  --benchmark-every 250 --expanded-benchmark --keep-checkpoints 2 --best-window 3 \
  >> "$run/train.log" 2>&1 < /dev/null &

printf 'PID %d\nLog %s/%s/train.log\n' "$!" "$PWD" "$run"
