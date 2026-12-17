#!/bin/bash
cd /home/bachdx2/DraftAnything/bio-cl
while [ ! -f results/dl/law_chain.done ]; do sleep 30; done
CUDA_VISIBLE_DEVICES=1 /home/bachdx2/envs/biocl/bin/python code/asof/generate_unchanged.py --gpu-util 0.80 > results/dl/gen_unchanged.log 2>&1
echo "$(date +%T) unchanged built" >> results/dl/unch_chain.done
