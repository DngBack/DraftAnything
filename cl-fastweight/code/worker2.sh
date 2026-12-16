#!/bin/bash
# usage: worker2.sh GPU -- pops jobs from queue.txt; waits for >= MINFREE MiB free; re-queues on OOM
cd /home/bachdx2/DraftAnything/cl-fastweight/code
. ../.venv/bin/activate
GPU=$1; MINFREE=${MINFREE:-9000}
while true; do
  free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i $GPU | tr -d ' ')
  if [ "$free" -lt "$MINFREE" ]; then sleep 60; continue; fi
  line=$(flock queue.lock bash -c 'l=$(head -n1 queue.txt); [ -n "$l" ] && sed -i 1d queue.txt; echo "$l"')
  [ -z "$line" ] && break
  out=$(echo "$line" | sed -E 's/.*--out ([^ ]+).*/\1/')
  [ -f "$out" ] && continue
  echo "[$(date +%m-%d\ %H:%M)] GPU$GPU start: $out" >> worker.log
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CUDA_VISIBLE_DEVICES=$GPU python synth_train.py $line > "${out%.json}.log" 2>&1
  rc=$?
  if [ $rc -ne 0 ] && grep -qiE "out of memory|cudaErrorMemoryAllocation" "${out%.json}.log"; then
    flock queue.lock bash -c "echo '$line' >> queue.txt"
    echo "[$(date +%m-%d\ %H:%M)] GPU$GPU OOM, requeued: $out" >> worker.log
    sleep 120
  else
    echo "[$(date +%m-%d\ %H:%M)] GPU$GPU done($rc): $out" >> worker.log
  fi
done
