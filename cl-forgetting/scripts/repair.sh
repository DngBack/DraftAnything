#!/usr/bin/env bash
# Re-run evaluation / proxies / extra axes for any run whose results are incomplete (resumable).
cd "$(dirname "$0")/.."
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
W=${1:-0}; NW=${2:-1}   # worker index / number of workers (disjoint run subsets)
n_ck() { ls -d "$1"/step_* 2>/dev/null | wc -l; }
n_ln() { [ -f "$1" ] && grep -c . "$1" || echo 0; }
for pass in 1 2 3 4; do
  todo=0
  k=0
  for r in runs/g1/q17_*_s0 runs/g1b/q17_*_s0 runs/g2/q17_*_s0; do
    [ -d "$r" ] || continue
    k=$((k+1)); [ $((k % NW)) -eq "$W" ] || continue
    c=$(n_ck "$r")
    if [ "$(n_ln $r/eval.jsonl)" -lt "$c" ]; then todo=1; .venv/bin/python src/evaluate.py --run "$r" >> "$r.eval.log" 2>&1; fi
    if [ "$(n_ln $r/proxies.jsonl)" -lt "$c" ]; then todo=1; .venv/bin/python src/kfac_proxy.py --run "$r" >> "$r.kfac.log" 2>&1; fi
    case "$r" in runs/g1*) if [ "$(n_ln $r/eval_extra.jsonl)" -lt "$c" ]; then todo=1; .venv/bin/python src/evaluate.py --run "$r" --only extra >> "$r.extra.log" 2>&1; fi;; esac
  done
  [ $todo -eq 0 ] && break
  sleep 600
done
echo "repair finished $(date)"
