#!/bin/bash
cd /home/bachdx2/DraftAnything/bio-cl
P=/home/bachdx2/envs/biocl/bin/python
export CUDA_VISIBLE_DEVICES=1
T=qwen3_8b_noswap_s1; L="--lora results/train/$T"
$P code/eval_mcq.py --model Qwen/Qwen3-8B $L --data data/processed/tempomed_conditions.jsonl --out results/train/tempo_$T.jsonl --conditions options_only,closed,prior,current,both --gpu-util 0.5 --max-len 8192 > results/train/tempo_$T.log 2>&1
$P code/eval_mcq.py --model Qwen/Qwen3-8B $L --data data/processed/version_controls.jsonl --out results/train/vc_$T.jsonl --conditions both --gpu-util 0.5 --max-len 8192 > results/train/vc_$T.log 2>&1
$P code/eval_mcq.py --model Qwen/Qwen3-8B $L --data data/asof/asof_eval_v1.jsonl --out results/train/asof_$T.jsonl --conditions closed,options_only,prior,current,both,both_rev,unrel_oth --gpu-util 0.5 --max-len 8192 > results/train/asof_$T.log 2>&1
echo done > results/dl/s1b_gpu1.done
