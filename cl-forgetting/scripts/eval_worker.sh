#!/usr/bin/env bash
# Fast evaluation worker (vLLM gen + judge, HF forward-pass metrics, K-FAC proxies), looping until
# every run in g1/g1b/g2 is fully evaluated and all 29 G2 jobs are trained.
cd "$(dirname "$0")/.."
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=.venv/bin/python
nl() { [ -f "$1" ] && grep -c . "$1" || echo 0; }
trained() {  # run dir has finished training (no train process writing into it)
  local r=$1
  case $r in runs/g2/*) [ -d "$r/step_0300" ] ;; *) true ;; esac
}
while true; do
  need_gen=(); need_eval=()
  for r in runs/g1/q17_*_s0 runs/g1b/q17_*_s0 runs/g2/q17_*_s0; do
    [ -d "$r" ] && trained "$r" || continue
    c=$(ls -d "$r"/step_* | wc -l)
    g=$(ls "$r"/gens_vllm/step_*.json 2>/dev/null | wc -l)
    lab=$(grep -l harm_labels "$r"/gens_vllm/step_*.json 2>/dev/null | wc -l)
    { [ "$g" -lt "$c" ] || [ "$lab" -lt "$c" ]; } && need_gen+=("$r")
    { [ "$(nl $r/eval_vllm.jsonl)" -lt "$c" ] || [ "$(nl $r/proxies.jsonl)" -lt "$c" ]; } && need_eval+=("$r")
  done
  if [ ${#need_gen[@]} -gt 0 ]; then
    $PY src/eval_vllm.py gen "${need_gen[@]}" >> runs/worker_gen.log 2>&1
    $PY src/eval_vllm.py judge "${need_gen[@]}" >> runs/worker_judge.log 2>&1
  fi
  for r in "${need_eval[@]}"; do
    $PY src/evaluate_fast.py --run "$r" >> "$r.fast.log" 2>&1
    [ "$(nl $r/proxies.jsonl)" -lt "$(ls -d $r/step_* | wc -l)" ] && $PY src/kfac_proxy.py --run "$r" >> "$r.kfac.log" 2>&1
    echo "evaluated $r $(date)"
  done
  n_g2=$(ls -d runs/g2/q17_*_s0/step_0300 2>/dev/null | wc -l)
  if [ ${#need_gen[@]} -eq 0 ] && [ ${#need_eval[@]} -eq 0 ] && [ "$n_g2" -ge 29 ]; then
    echo "ALL DONE $(date)"; break
  fi
  if [ ${#need_gen[@]} -eq 0 ] && [ ${#need_eval[@]} -eq 0 ]; then sleep 300; else sleep 30; fi
done
