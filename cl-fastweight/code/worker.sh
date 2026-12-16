#!/bin/bash
# usage: worker.sh GPU   -- pops lines from queue.txt (flock) and runs them sequentially
cd /home/bachdx2/DraftAnything/cl-fastweight/code
. ../.venv/bin/activate
GPU=$1
while true; do
  line=$(flock queue.lock bash -c 'l=$(head -n1 queue.txt); [ -n "$l" ] && sed -i 1d queue.txt; echo "$l"')
  [ -z "$line" ] && break
  out=$(echo "$line" | sed -E 's/.*--out ([^ ]+).*/\1/')
  [ -f "$out" ] && continue
  echo "[$(date +%H:%M)] GPU$GPU start: $line" >> worker.log
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CUDA_VISIBLE_DEVICES=$GPU python synth_train.py $line > "${out%.json}.log" 2>&1
  echo "[$(date +%H:%M)] GPU$GPU done($?): $out" >> worker.log
done
