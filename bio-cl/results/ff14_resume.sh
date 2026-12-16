#!/bin/bash
cd /home/bachdx2/DraftAnything/bio-cl
export CUDA_VISIBLE_DEVICES=1
P=/home/bachdx2/envs/biocl/bin/python
D=data/processed/tempomed_conditions.jsonl
$P code/freeform_generate.py --model Qwen/Qwen3-14B --data $D --out results/ff14_test_both_cad.jsonl --methods both,cad --alpha 4 --split test --batch 8 > results/ff14_both_cad.log 2>&1 \
&& $P code/freeform_generate.py --model Qwen/Qwen3-14B --data $D --out results/ff14_test_rcd_a2.jsonl --methods rcd --alpha 2 --split test --batch 8 > results/ff14_rcd.log 2>&1
echo "exit $?" > results/ff14_resume.done
