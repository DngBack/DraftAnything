#!/bin/bash
cd "$(dirname "$0")/../.."
P=/home/bachdx2/envs/biocl/bin/python
export CUDA_VISIBLE_DEVICES=1
M=Qwen/Qwen3-14B
for A in swap noswap; do
  F=""; [ $A = noswap ] && F="--filter-mapping original --match-steps 473"
  T=qwen3_14b_$A
  [ -f results/train/$T/adapter_config.json ] || $P code/train/train_lora.py --model $M $F --data data/train/swap_train.jsonl --out results/train/$T > results/train/$T.log 2>&1
done
for T in qwen3_14b_base qwen3_14b_swap qwen3_14b_noswap; do
  L=""; [ $T != qwen3_14b_base ] && L="--lora results/train/$T"
  $P code/eval_mcq.py --model $M $L --data data/processed/tempomed_conditions.jsonl --out results/train/tempo_$T.jsonl --conditions options_only,closed,prior,current,both --gpu-util 0.4 --max-len 8192 > results/train/tempo_$T.log 2>&1
  $P code/eval_mcq.py --model $M $L --data data/processed/version_controls.jsonl --out results/train/vc_$T.jsonl --conditions both --gpu-util 0.4 --max-len 8192 > results/train/vc_$T.log 2>&1
  $P code/eval_mcq.py --model $M $L --data data/asof/asof_eval_v1.jsonl --out results/train/asof_$T.jsonl --conditions closed,options_only,prior,current,both,both_rev,unrel_oth --gpu-util 0.4 --max-len 8192 > results/train/asof_$T.log 2>&1
done
date +%T > results/dl/q14_chain.done
