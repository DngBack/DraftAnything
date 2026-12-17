#!/bin/bash
cd /home/bachdx2/DraftAnything/bio-cl
P=/home/bachdx2/envs/biocl/bin/python
while [ ! -f results/train/train_chain.done ]; do sleep 30; done
export CUDA_VISIBLE_DEVICES=0
for A in swap noswap; do
  $P code/eval_mcq.py --model Qwen/Qwen3-8B --lora results/train/qwen3_8b_$A --data data/asof/asof_eval_v1.jsonl --out results/train/asof_qwen3_8b_$A.jsonl --conditions closed,options_only,prior,current,both,both_rev,unrel_oth --gpu-util 0.25 --max-len 8192 > results/train/asof_$A.log 2>&1
done
# base model in bf16 on the same GPU for a like-for-like comparison
$P code/eval_mcq.py --model Qwen/Qwen3-8B --data data/asof/asof_eval_v1.jsonl --out results/train/asof_qwen3_8b_base.jsonl --conditions closed,options_only,prior,current,both,both_rev,unrel_oth --gpu-util 0.25 --max-len 8192 > results/train/asof_base.log 2>&1
echo "$(date +%T) done" >> results/train/train_eval2.done
