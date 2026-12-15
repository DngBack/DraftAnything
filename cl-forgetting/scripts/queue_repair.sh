#!/usr/bin/env bash
cd "$(dirname "$0")/.."
while pgrep -f "g2_lane.sh|extra_g1.sh" >/dev/null; do sleep 300; done
scripts/repair.sh 0 2 > runs/repair_w0.log 2>&1 &
scripts/repair.sh 1 2 > runs/repair_w1.log 2>&1 &
wait
