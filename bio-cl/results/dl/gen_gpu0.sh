#!/bin/bash
cd /home/bachdx2/DraftAnything/bio-cl

export CUDA_VISIBLE_DEVICES=1
P=/home/bachdx2/envs/biocl/bin/python
$P code/asof/generate_items.py --domain medicine --inp data/asof/med_candidates.jsonl --out data/asof/med_generated.jsonl --gpu-util 0.55 > results/dl/gen_med.log 2>&1
$P code/asof/generate_items.py --domain software --inp data/asof/software_candidates.jsonl --out data/asof/software_generated.jsonl --gpu-util 0.55 > results/dl/gen_sw.log 2>&1
echo "$(date +%T) gen done" >> results/dl/gen_gpu0.done
