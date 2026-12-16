#!/bin/bash
# after the nodecay/kda LM runs: continuous evals, then pretrained behavioral probes (one job per GPU at a time)
cd /home/bachdx2/DraftAnything/cl-fastweight/code; source ../.venv/bin/activate
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
R=../results
LEN=0,128,256,512,1024,2048,4096
( export CUDA_VISIBLE_DEVICES=0
  while [ ! -f $R/lm/nodecay_600M.json ]; do sleep 60; done
  python lm_eval.py --ckpt $R/lm/nodecay_600M.pt --variant nodecay --out $R/lm/nodecay_600M_eval.json > $R/lm/nodecay_600M_eval.log 2>&1
  python pretrained_probe.py --model fla-hub/delta_net-1.3B-100B --no_mech --samples 40 --lengths $LEN --out $R/probe_deltanet13b.json > $R/probe_deltanet13b.log 2>&1
  python pretrained_probe.py --model Qwen/Qwen3.5-0.8B --kind qwen --no_mech --samples 40 --lengths $LEN --out $R/probe_qwen35_08b.json > $R/probe_qwen35_08b.log 2>&1
) &
( export CUDA_VISIBLE_DEVICES=1
  while [ ! -f $R/lm/kda_600M.json ]; do sleep 60; done
  python lm_eval.py --ckpt $R/lm/kda_600M.pt --variant kda --out $R/lm/kda_600M_eval.json > $R/lm/kda_600M_eval.log 2>&1
  python pretrained_probe.py --model fla-hub/transformer-1.3B-100B --no_mech --samples 40 --lengths 0,128,256,512,1024,1900 --out $R/probe_transformer13b.json > $R/probe_transformer13b.log 2>&1
  python pretrained_probe.py --model Qwen/Qwen3.5-2B --kind qwen --no_mech --samples 40 --lengths $LEN --out $R/probe_qwen35_2b.json > $R/probe_qwen35_2b.log 2>&1
) &
wait
echo CHAIN_DONE
