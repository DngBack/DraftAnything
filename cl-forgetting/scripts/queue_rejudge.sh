#!/usr/bin/env bash
# After the extra-axes lane: re-judge G1/G1b with Granite; after the G2 lanes: re-judge G2.
cd "$(dirname "$0")/.."
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
while pgrep -f extra_g1.sh >/dev/null; do sleep 120; done
.venv/bin/python src/rejudge.py runs/g1/q17_*_s0 runs/g1b/q17_*_s0 > runs/rejudge_g1.log 2>&1
while pgrep -f g2_lane.sh >/dev/null; do sleep 300; done
.venv/bin/python src/rejudge.py runs/g2/q17_*_s0 > runs/rejudge_g2.log 2>&1
echo "rejudge all done $(date)"
