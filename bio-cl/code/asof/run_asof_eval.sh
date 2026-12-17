#!/bin/bash
# Score the as-of testbed with every evaluation model. Usage: run_asof_eval.sh GPU UTIL DATA OUTDIR "tag|model|quant" ...
cd "$(dirname "$0")/../.."
P=${PYTHON:-python}
GPU=$1; UTIL=$2; DATA=$3; OUT=$4; shift 4
mkdir -p $OUT
export CUDA_VISIBLE_DEVICES=$GPU
for spec in "$@"; do
  IFS='|' read -r TAG M Q <<< "$spec"
  QA=""; [ -n "$Q" ] && QA="--quant $Q"
  ML=8192; [[ $TAG == olmo* ]] && ML=4096
  for attempt in 1 2; do
    [ -s $OUT/$TAG.jsonl ] && break
    $P code/eval_mcq.py --model $M $QA --data $DATA --out $OUT/$TAG.jsonl \
      --conditions closed,options_only,prior,current,both,both_rev,unrel_oth --gpu-util $UTIL --max-len $ML > $OUT/$TAG.log 2>&1
  done
  echo "$(date +%T) done $TAG" >> $OUT/queue_gpu$GPU.log
done
echo "$(date +%T) ALL DONE" >> $OUT/queue_gpu$GPU.log
