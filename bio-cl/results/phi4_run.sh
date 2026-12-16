#!/bin/bash
cd /home/bachdx2/DraftAnything/bio-cl
export CUDA_VISIBLE_DEVICES=1
P=/home/bachdx2/envs/biocl/bin/python
M=microsoft/phi-4
T=data/processed/tempomed_conditions.jsonl
/home/bachdx2/envs/biocl/bin/hf download $M --exclude "*.gguf" > results/phi4_download.log 2>&1 || { echo "exit download" > results/phi4_run.done; exit 1; }
$P code/eval_mcq.py --model $M --data $T --out results/phi4_v2.jsonl --conditions options_only,closed,prior,current,both,rag,rag_latest --gpu-util 0.34 > results/phi4_v2.log 2>&1 \
&& $P code/eval_mcq.py --model $M --data $T --out results/phi4_ragsplit.jsonl --conditions rag_tgt,rag_oth --gpu-util 0.34 > results/phi4_ragsplit.log 2>&1 \
&& $P code/eval_mcq.py --model $M --data $T --out results/phi4_vrag.jsonl --conditions vrag_tgt,vrag_oth,vrag_all --gpu-util 0.34 > results/phi4_vrag.log 2>&1 \
&& $P code/eval_mcq.py --model $M --data data/processed/driftmed_versioned.jsonl --out results/dm_phi4.jsonl --conditions closed,prior,current,both --gpu-util 0.34 --max-len 4096 > results/dm_phi4.log 2>&1
echo "exit $?" > results/phi4_run.done
