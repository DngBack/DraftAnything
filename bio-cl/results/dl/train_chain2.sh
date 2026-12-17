#!/bin/bash
cd /home/bachdx2/DraftAnything/bio-cl
P=/home/bachdx2/envs/biocl/bin/python
while [ ! -f results/train/train_eval2.done ]; do sleep 30; done
export CUDA_VISIBLE_DEVICES=0
EV() { # model lora tag
  L=""; [ -n "$2" ] && L="--lora $2"
  [ -s results/train/tempo_$3.jsonl ] || $P code/eval_mcq.py --model $1 $L --data data/processed/tempomed_conditions.jsonl --out results/train/tempo_$3.jsonl --conditions options_only,closed,prior,current,both --gpu-util 0.25 --max-len 8192 > results/train/tempo_$3.log 2>&1
  [ -s results/train/vc_$3.jsonl ] || $P code/eval_mcq.py --model $1 $L --data data/processed/version_controls.jsonl --out results/train/vc_$3.jsonl --conditions both --gpu-util 0.25 --max-len 8192 > results/train/vc_$3.log 2>&1
  [ -s results/train/asof_$3.jsonl ] || $P code/eval_mcq.py --model $1 $L --data data/asof/asof_eval_v1.jsonl --out results/train/asof_$3.jsonl --conditions closed,options_only,prior,current,both,both_rev,unrel_oth --gpu-util 0.25 --max-len 8192 > results/train/asof_$3.log 2>&1
}
M=unsloth/Llama-3.1-8B-Instruct
[ -f results/train/llama31_8b_swap/adapter_config.json ] || $P code/train/train_lora.py --model $M --data data/train/swap_train.jsonl --out results/train/llama31_8b_swap > results/train/llama31_8b_swap.log 2>&1
S=$(python3 -c "import json;print(json.load(open('results/train/llama31_8b_swap/train_args.json'))['steps'])")
[ -f results/train/llama31_8b_noswap/adapter_config.json ] || $P code/train/train_lora.py --model $M --data data/train/swap_train.jsonl --filter-mapping original --match-steps $S --out results/train/llama31_8b_noswap > results/train/llama31_8b_noswap.log 2>&1
EV $M "" llama31_8b_base; EV $M results/train/llama31_8b_swap llama31_8b_swap; EV $M results/train/llama31_8b_noswap llama31_8b_noswap
M=Qwen/Qwen3-8B
[ -f results/train/qwen3_8b_swap_s1/adapter_config.json ] || $P code/train/train_lora.py --model $M --seed 1 --data data/train/swap_train.jsonl --out results/train/qwen3_8b_swap_s1 > results/train/qwen3_8b_swap_s1.log 2>&1
[ -f results/train/qwen3_8b_noswap_s1/adapter_config.json ] || $P code/train/train_lora.py --model $M --seed 1 --data data/train/swap_train.jsonl --filter-mapping original --match-steps 473 --out results/train/qwen3_8b_noswap_s1 > results/train/qwen3_8b_noswap_s1.log 2>&1
EV $M results/train/qwen3_8b_swap_s1 qwen3_8b_swap_s1; EV $M results/train/qwen3_8b_noswap_s1 qwen3_8b_noswap_s1
echo "$(date +%T) done" >> results/train/train_chain2.done
