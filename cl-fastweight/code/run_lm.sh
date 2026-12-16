#!/bin/bash
# usage: run_lm.sh GPU VARIANT [VARIANT...]  -- runs LM trainings sequentially on one GPU
cd /home/bachdx2/DraftAnything/cl-fastweight/code
. ../.venv/bin/activate
GPU=$1; shift
for v in "$@"; do
  out=../results/lm/${v}_600M.json
  [ -f $out ] && continue
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CUDA_VISIBLE_DEVICES=$GPU python lm_train.py --variant $v --tokens 6e8 --micro 2 --accum 32 --lr 1.5e-3 --out $out > ${out%.json}.log 2>&1
done
