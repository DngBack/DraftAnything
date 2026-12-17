#!/bin/bash
cd /home/bachdx2/DraftAnything/bio-cl
while [ ! -f results/dl/pipeline_v1.done ]; do sleep 30; done
D=data/asof/asof_eval_v1.jsonl; O=results/asof_v1
# GPU0 (about 27 GB free): small models, one at a time
setsid nohup code/asof/run_asof_eval.sh 0 0.17 $D $O "qwen3_4b|Qwen/Qwen3-4B|" "llama31_8b|unsloth/Llama-3.1-8B-Instruct|fp8" "granite33_8b|ibm-granite/granite-3.3-8b-instruct|fp8" "olmo2_7b|allenai/OLMo-2-1124-7B-Instruct|fp8" "qwen3_8b|Qwen/Qwen3-8B|fp8" > $O.gpu0.out 2>&1 < /dev/null &
# GPU1: wait for training chain, then larger models
while [ ! -f results/train/train_chain.done ]; do sleep 60; done
setsid nohup code/asof/run_asof_eval.sh 1 0.85 $D $O "qwen3_14b|Qwen/Qwen3-14B|" "qwen3_32b|Qwen/Qwen3-32B-FP8|" "phi4|microsoft/phi-4|" "olmo2_13b|allenai/OLMo-2-1124-13B-Instruct|" "mistral24b|mistralai/Mistral-Small-3.2-24B-Instruct-2506|fp8" "gemma3_12b|unsloth/gemma-3-12b-it|" "olmo2_32b|allenai/OLMo-2-0325-32B-Instruct|fp8" "llama33_70b|unsloth/Llama-3.3-70B-Instruct|fp8" "qwen25_72b|Qwen/Qwen2.5-72B-Instruct-AWQ|" > $O.gpu1.out 2>&1 < /dev/null &
