#!/bin/bash
cd "$(dirname "$0")/../.."
P=/home/bachdx2/envs/biocl/bin/python
GPU=$1; shift
export CUDA_VISIBLE_DEVICES=$GPU
for spec in "$@"; do
  IFS='|' read -r T M A <<< "$spec"; L=""; [ -n "$A" ] && L="--lora $A"
  [ -s results/train/law_$T.jsonl ] || $P code/eval_mcq.py --model $M $L --data data/asof/asof_eval_law.jsonl --out results/train/law_$T.jsonl --conditions closed,options_only,prior,current,both,both_rev,unrel_oth --gpu-util 0.35 --max-len 8192 > results/train/law_$T.log 2>&1
  mkdir -p results/asof_unch
  [ -s results/asof_unch/$T.jsonl ] || $P code/eval_mcq.py --model $M $L --data data/asof/asof_eval_unchanged.jsonl --out results/asof_unch/$T.jsonl --conditions closed,prior,current,both,both_rev --gpu-util 0.35 --max-len 8192 > results/asof_unch/$T.log 2>&1
done
echo done > results/dl/law_transfer_gpu$GPU.done
