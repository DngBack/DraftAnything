#!/usr/bin/env bash
# Wait for G1 lanes, compute K-FAC proxies for G1 runs, then launch G1b lanes.
cd "$(dirname "$0")/.."
while pgrep -f pilot_g1.sh >/dev/null; do sleep 60; done
for r in runs/g1/q17_*_s0; do [ -d "$r" ] && .venv/bin/python src/kfac_proxy.py --run "$r" > "$r.kfac.log" 2>&1; done
scripts/pilot_g1b.sh alpaca > runs/lane_g1b_alpaca.log 2>&1 &
scripts/pilot_g1b.sh gsm8k > runs/lane_g1b_gsm8k.log 2>&1 &
wait
