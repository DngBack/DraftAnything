#!/bin/bash
# Waits for the Llama seed-1 chain, then regenerates every table, the paper and the supplement.
cd "$(dirname "$0")/../.."
while [ ! -f results/dl/llama_s1.done ]; do sleep 60; done
export PYTHONPATH=code
python code/train/train_analysis.py > results/dl/finalize_train.txt 2>&1
bash code/make_neurips.sh > results/dl/finalize_paper.txt 2>&1
python code/make_supplement.py > results/dl/finalize_supp.txt 2>&1
date +%T > results/dl/finalize.done
