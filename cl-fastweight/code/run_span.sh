#!/bin/bash
# S1: span vs key dim ; S2: fixed state, key/value allocation
cd /home/bachdx2/DraftAnything/cl-fastweight/code
. ../.venv/bin/activate
jobs_list=()
for seed in 0 1; do
  for kind in gdn deltanet; do
    for hd in 16 32 64 128; do
      jobs_list+=("--kind $kind --head_dim $hd --expand_v 1 --seed $seed --out ../results/span/S1_${kind}_hd${hd}_s${seed}.json")
    done
  done
  for cfg in "32 4" "64 1" "128 0.25"; do
    set -- $cfg
    jobs_list+=("--kind gdn --head_dim $1 --expand_v $2 --seed $seed --out ../results/span/S2_gdn_k$1_ev$2_s${seed}.json")
  done
done
mkdir -p ../results/span
i=0
for j in "${jobs_list[@]}"; do
  gpu=$((i % 2))
  CUDA_VISIBLE_DEVICES=$gpu python synth_train.py --mode span --steps 15000 $j > ../results/span/log_$i.txt 2>&1 &
  i=$((i+1))
  # at most 6 concurrent
  while [ $(jobs -r | wc -l) -ge 6 ]; do sleep 10; done
done
wait
echo ALLDONE
