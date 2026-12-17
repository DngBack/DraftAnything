#!/bin/bash
cd /home/bachdx2/DraftAnything/bio-cl
P=/home/bachdx2/envs/biocl/bin/python
while [ ! -f results/dl/unch_chain.done ]; do sleep 30; done
code/asof/run_asof_eval.sh 1 0.85 data/asof/asof_eval_law.jsonl results/asof_law "qwen3_4b|Qwen/Qwen3-4B|" "qwen3_8b|Qwen/Qwen3-8B|" "qwen3_14b|Qwen/Qwen3-14B|" "qwen3_32b|Qwen/Qwen3-32B-FP8|" "olmo2_7b|allenai/OLMo-2-1124-7B-Instruct|" "olmo2_13b|allenai/OLMo-2-1124-13B-Instruct|" "phi4|microsoft/phi-4|" "mistral24b|mistralai/Mistral-Small-3.2-24B-Instruct-2506|fp8" "llama31_8b|unsloth/Llama-3.1-8B-Instruct|" "gemma3_12b|unsloth/gemma-3-12b-it|" "granite33_8b|ibm-granite/granite-3.3-8b-instruct|" "olmo2_32b|allenai/OLMo-2-0325-32B-Instruct|fp8" "llama33_70b|unsloth/Llama-3.3-70B-Instruct|fp8" "qwen25_72b|Qwen/Qwen2.5-72B-Instruct-AWQ|"
export CUDA_VISIBLE_DEVICES=1
mkdir -p results/asof_unch results/asof_ff
U=data/asof/asof_eval_unchanged.jsonl
for spec in "qwen3_8b_base|Qwen/Qwen3-8B|" "qwen3_8b_swap|Qwen/Qwen3-8B|results/train/qwen3_8b_swap" "qwen3_8b_noswap|Qwen/Qwen3-8B|results/train/qwen3_8b_noswap"; do
  IFS='|' read -r T M A <<< "$spec"; L=""; [ -n "$A" ] && L="--lora $A"
  [ -s results/asof_unch/$T.jsonl ] || $P code/eval_mcq.py --model $M $L --data $U --out results/asof_unch/$T.jsonl --conditions closed,prior,current,both,both_rev --gpu-util 0.6 --max-len 8192 > results/asof_unch/$T.log 2>&1
  [ -s results/asof_ff/$T.jsonl ] || $P code/asof/freeform_asof.py gen --model $M $L --out results/asof_ff/$T.jsonl --gpu-util 0.6 > results/asof_ff/$T.log 2>&1
done
for T in qwen3_8b_base qwen3_8b_swap qwen3_8b_noswap; do
  [ -s results/asof_ff/${T}_judged.jsonl ] || $P code/asof/freeform_asof.py judge --inp results/asof_ff/$T.jsonl --out results/asof_ff/${T}_judged.jsonl --gpu-util 0.8 > results/asof_ff/${T}_judge.log 2>&1
done
echo "$(date +%T) done" >> results/dl/final_gpu1.done
