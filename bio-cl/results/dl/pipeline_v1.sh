#!/bin/bash
cd /home/bachdx2/DraftAnything/bio-cl
P=/home/bachdx2/envs/biocl/bin/python
while [ ! -f results/dl/gen_gpu0.done ]; do sleep 30; done
export CUDA_VISIBLE_DEVICES=1
for d in med software; do
  $P code/asof/verify_items.py --inp data/asof/${d}_generated.jsonl --out data/asof/${d}_verified.jsonl --gpu-util 0.40 > results/dl/verify_$d.log 2>&1
done
$P code/asof/build_asof_eval.py data/asof/med_verified.jsonl data/asof/software_verified.jsonl --out data/asof/asof_eval_v1.jsonl > results/dl/build_v1.log 2>&1
echo "$(date +%T) v1 built" >> results/dl/pipeline_v1.done
