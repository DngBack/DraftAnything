#!/usr/bin/env bash
cd "$(dirname "$0")/.."
for r in runs/g1/q17_*_s0 runs/g1b/q17_*_s0; do
  [ -d "$r" ] && .venv/bin/python src/evaluate.py --run "$r" --only extra > "$r.extra.log" 2>&1 && echo "done $r $(date)"
done
