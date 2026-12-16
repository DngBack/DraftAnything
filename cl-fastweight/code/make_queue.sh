#!/bin/bash
cd /home/bachdx2/DraftAnything/cl-fastweight/code
mkdir -p ../results/sad ../results/span2
: > queue.txt
for seed in 0 1 2; do for k in custom_sad custom_gdn custom_kda custom_nodecay gdn; do
  echo "--mode sar --steps 15000 --kind $k --seed $seed --out ../results/sad/${k}_s${seed}.json" >> queue.txt; done; done
for seed in 0 1 2; do
  for kind in gdn deltanet; do for hd in 32 64 128; do
    echo "--mode span --steps 15000 --kind $kind --head_dim $hd --expand_v 1 --seed $seed --out ../results/span2/S1_${kind}_hd${hd}_s${seed}.json" >> queue.txt; done; done
  for cfg in "32 4" "128 0.25"; do set -- $cfg; for kind in gdn deltanet; do
    echo "--mode span --steps 15000 --kind $kind --head_dim $1 --expand_v $2 --seed $seed --out ../results/span2/S2_${kind}_k$1_ev$2_s${seed}.json" >> queue.txt; done; done
done
wc -l queue.txt
