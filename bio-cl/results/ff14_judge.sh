#!/bin/bash
cd /home/bachdx2/DraftAnything/bio-cl/results
until [ -f ff14_resume.done ]; do sleep 30; done
grep -q "exit 0" ff14_resume.done || exit 1
python3 - <<'PY'
import json
out=open('ff14_test_merged.jsonl','w'); n=0
for f,keep in [('ff14_test_a4.jsonl',{'closed','route'}),('ff14_test_both_cad.jsonl',{'both','cad'}),('ff14_test_rcd_a2.jsonl',{'rcd'})]:
    for l in open(f):
        if json.loads(l)['method'] in keep: out.write(l); n+=1
print(n)
PY
export CUDA_VISIBLE_DEVICES=1
/home/bachdx2/envs/biocl/bin/python ../code/judge_freeform.py --model Qwen/Qwen3-32B-FP8 --data ../data/processed/tempomed_conditions.jsonl --gen ff14_test_merged.jsonl --out ff14_test_judged.jsonl > ff14_judge.log 2>&1
echo "exit $?" > ff14_judge.done
