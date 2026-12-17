#!/bin/bash
# Regenerate every NeurIPS table from result files, then compile. Run from bio-cl.
set -e
export PYTHONPATH=code
R=$(ls results/asof_v1/*.jsonl | grep -v probe)
python code/asof/asof_analysis.py --data data/asof/asof_eval_v1.jsonl --results $R --out results/ASOF_V1 > /dev/null
python code/asof/asym_pooled.py data/asof/asof_eval_v1.jsonl $R
if [ -s data/asof/asof_eval_law.jsonl ] && ls results/asof_law/*.jsonl > /dev/null 2>&1; then
  python code/asof/asof_analysis.py --data data/asof/asof_eval_law.jsonl --results results/asof_law/*.jsonl --out results/ASOF_LAW > /dev/null
  python code/asof/asym_pooled.py data/asof/asof_eval_law.jsonl results/asof_law/*.jsonl
  python code/asof/asof_tables.py results/ASOF_V1.json results/ASOF_LAW.json
else
  python code/asof/asof_tables.py results/ASOF_V1.json
fi
python code/asof/testbed_stats.py > /dev/null
python code/diag_summary.py latex > /dev/null
python code/train/train_analysis.py latex > /dev/null
python code/mech_table.py > /dev/null
[ -f data/asof/asof_eval_unchanged.jsonl ] && python code/asof/unch_ff_analysis.py > /dev/null || true
cd neurips && (pdflatex -interaction=nonstopmode main.tex > /dev/null; bibtex main > /dev/null; pdflatex -interaction=nonstopmode main.tex > /dev/null; pdflatex -interaction=nonstopmode main.tex | grep -E "Output written")
