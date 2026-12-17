#!/bin/bash
cd /home/bachdx2/DraftAnything/bio-cl
P=/home/bachdx2/envs/biocl/bin/python
export CUDA_VISIBLE_DEVICES=0
for spec in "qwen3_8b|Qwen/Qwen3-8B" "olmo2_7b|allenai/OLMo-2-1124-7B-Instruct"; do
  IFS='|' read -r T M <<< "$spec"
  $P code/mech_logitlens.py --model $M --out results/mech/lens_$T.json > results/mech/lens_$T.log 2>&1
  $P code/mech_steer.py --model $M --lams 0 --layer-stride 1000 --out results/mech/steer_${T}_both.json > results/mech/steer_${T}_both.log 2>&1
done
echo done >> results/mech/mech_gpu0.done
