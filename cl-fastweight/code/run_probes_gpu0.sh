#!/bin/bash
cd /home/bachdx2/DraftAnything/cl-fastweight/code; source ../.venv/bin/activate
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CUDA_VISIBLE_DEVICES=0
R=../results; LEN=0,128,256,512,1024,2048,4096
python pretrained_probe.py --model fla-hub/delta_net-1.3B-100B --no_mech --samples 40 --lengths $LEN --out $R/probe_deltanet13b.json > $R/probe_deltanet13b.log 2>&1
python pretrained_probe.py --model Qwen/Qwen3.5-0.8B --kind qwen --no_mech --samples 40 --lengths $LEN --out $R/probe_qwen35_08b.json > $R/probe_qwen35_08b.log 2>&1
echo GPU0_DONE
