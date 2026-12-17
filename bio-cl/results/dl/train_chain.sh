#!/bin/bash
cd /home/bachdx2/DraftAnything/bio-cl
P=/home/bachdx2/envs/biocl/bin/python

export CUDA_VISIBLE_DEVICES=1
mkdir -p results/train
[ -f results/train/qwen3_8b_swap/adapter_config.json ] || $P code/train/train_lora.py --model Qwen/Qwen3-8B --data data/train/swap_train.jsonl --out results/train/qwen3_8b_swap > results/train/qwen3_8b_swap.log 2>&1
STEPS=$(python3 -c "import json;print(json.load(open('results/train/qwen3_8b_swap/train_args.json'))['steps'])")
[ -f results/train/qwen3_8b_noswap/adapter_config.json ] || $P code/train/train_lora.py --model Qwen/Qwen3-8B --data data/train/swap_train.jsonl --filter-mapping original --match-steps $STEPS --out results/train/qwen3_8b_noswap > results/train/qwen3_8b_noswap.log 2>&1
for A in swap noswap; do
  $P code/eval_mcq.py --model Qwen/Qwen3-8B --lora results/train/qwen3_8b_$A --data data/processed/tempomed_conditions.jsonl --out results/train/tempo_qwen3_8b_$A.jsonl --conditions options_only,closed,prior,current,both --gpu-util 0.30 --max-len 8192 > results/train/tempo_$A.log 2>&1
  $P code/eval_mcq.py --model Qwen/Qwen3-8B --lora results/train/qwen3_8b_$A --data data/processed/version_controls.jsonl --out results/train/vc_qwen3_8b_$A.jsonl --conditions both --gpu-util 0.30 --max-len 8192 > results/train/vc_$A.log 2>&1
done
echo "$(date +%T) train chain done" >> results/train/train_chain.done
