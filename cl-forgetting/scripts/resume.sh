#!/usr/bin/env bash
# Resume the pipeline (all steps resumable). Detached with setsid so jobs survive the session.
cd "$(dirname "$0")/.."
setsid nohup scripts/train_lane.sh 0 2 >> runs/train_lane_0.log 2>&1 < /dev/null &
setsid nohup scripts/train_lane.sh 1 2 >> runs/train_lane_1.log 2>&1 < /dev/null &
setsid nohup scripts/eval_worker.sh >> runs/eval_worker.log 2>&1 < /dev/null &
echo "resumed $(date)"
