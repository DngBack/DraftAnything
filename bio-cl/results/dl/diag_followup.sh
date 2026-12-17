#!/bin/bash
cd /home/bachdx2/DraftAnything/bio-cl
while pgrep -f "run_diagnostics.sh 1 " >/dev/null; do sleep 20; done
code/run_diagnostics.sh 1 0.80 "olmo2_7b|allenai/OLMo-2-1124-7B-Instruct|" "qwen3_14b|Qwen/Qwen3-14B|" "qwen3_4b|Qwen/Qwen3-4B|"
