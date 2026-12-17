#!/bin/bash
cd /home/bachdx2/DraftAnything/bio-cl
P=/home/bachdx2/envs/biocl/bin/python
export CUDA_VISIBLE_DEVICES=0
M=unsloth/Llama-3.1-8B-Instruct
for A in swap noswap; do
  F=""; [ $A = noswap ] && F="--filter-mapping original --match-steps 473"
  [ -f results/train/llama31_8b_${A}_s1/adapter_config.json ] || $P code/train/train_lora.py --model $M --seed 1 $F --data data/train/swap_train.jsonl --out results/train/llama31_8b_${A}_s1 > results/train/llama31_8b_${A}_s1.log 2>&1
  T=llama31_8b_${A}_s1; L="--lora results/train/$T"
  $P code/eval_mcq.py --model $M $L --data data/processed/tempomed_conditions.jsonl --out results/train/tempo_$T.jsonl --conditions options_only,closed,prior,current,both --gpu-util 0.25 --max-len 8192 > results/train/tempo_$T.log 2>&1
  $P code/eval_mcq.py --model $M $L --data data/processed/version_controls.jsonl --out results/train/vc_$T.jsonl --conditions both --gpu-util 0.25 --max-len 8192 > results/train/vc_$T.log 2>&1
  $P code/eval_mcq.py --model $M $L --data data/asof/asof_eval_v1.jsonl --out results/train/asof_$T.jsonl --conditions closed,options_only,prior,current,both,both_rev,unrel_oth --gpu-util 0.25 --max-len 8192 > results/train/asof_$T.log 2>&1
done
echo done > results/dl/llama_s1.done
