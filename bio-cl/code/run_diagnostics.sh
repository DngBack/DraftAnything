#!/bin/bash
# Diagnostics for every model in the paper configuration. Usage: run_diagnostics.sh GPU UTIL "tag|model|quant" ...
cd "$(dirname "$0")/.."
P=${PYTHON:-python}
GPU=$1; UTIL=$2; shift 2
export CUDA_VISIBLE_DEVICES=$GPU
for spec in "$@"; do
  IFS='|' read -r TAG M Q <<< "$spec"
  QA=""; [ -n "$Q" ] && QA="--quant $Q"
  O=results/diag
  [ -s $O/vc_$TAG.jsonl ] || $P code/eval_mcq.py --model $M $QA --data data/processed/version_controls.jsonl --out $O/vc_$TAG.jsonl --conditions both --gpu-util $UTIL --max-len 4096 > $O/vc_$TAG.log 2>&1
  [ -s $O/neg_$TAG.jsonl ] || $P code/eval_mcq.py --model $M $QA --data data/processed/negative_controls.jsonl --out $O/neg_$TAG.jsonl --conditions unrel_oth --gpu-util $UTIL --max-len 4096 > $O/neg_$TAG.log 2>&1
  [ -s $O/progress_$TAG.jsonl ] || $P code/probe_progress_prior.py --model $M $QA --gpu-util $UTIL --out $O/progress_$TAG.jsonl > $O/progress_$TAG.log 2>&1
  [ -s $O/progress_pass_$TAG.jsonl ] || $P code/probe_progress_prior.py --source passages --model $M $QA --gpu-util $UTIL --out $O/progress_pass_$TAG.jsonl > $O/progress_pass_$TAG.log 2>&1
  echo "$(date +%T) done $TAG" >> $O/queue_gpu$GPU.log
done
echo "$(date +%T) ALL DONE" >> results/diag/queue_gpu$GPU.log
