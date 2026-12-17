#!/bin/bash
cd /home/bachdx2/DraftAnything/bio-cl
P=/home/bachdx2/envs/biocl/bin/python
while kill -0 154908 2>/dev/null; do sleep 30; done
export CUDA_VISIBLE_DEVICES=1
[ -s data/asof/law_generated.jsonl ] || $P code/asof/generate_items.py --domain law --inp data/asof/law_candidates.jsonl --out data/asof/law_generated.jsonl --gpu-util 0.80 > results/dl/gen_law.log 2>&1
[ -s data/asof/law_verified.jsonl ] || $P code/asof/verify_items.py --inp data/asof/law_generated.jsonl --out data/asof/law_verified.jsonl --gpu-util 0.80 > results/dl/verify_law.log 2>&1
$P code/asof/build_asof_eval.py data/asof/law_verified.jsonl --out data/asof/asof_eval_law.jsonl > results/dl/build_law.log 2>&1
echo "$(date +%T) law built" >> results/dl/law_chain.done
