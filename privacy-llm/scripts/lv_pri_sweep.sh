#!/usr/bin/env bash
# LatentVault vs PrivacyRestore on Pri-DDXPlus (Llama-2-7B-chat cloud), one job at a time (~20 GB VRAM).
#   bash scripts/lv_pri_sweep.sh   -> reports/latentvault/lvpri_*.json, logs runs/lv/pri/*.log
set -u
cd "$(dirname "$0")/.."
mkdir -p runs/lv/pri
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
CONFIGS=${CONFIGS:-"1:0.0:0.0 16:0.0:0.1 16:0.1:0.1 64:0.0:0.1 4:0.0:0.1"}
for c in $CONFIGS; do
  IFS=: read K LAM G <<< "$c"
  out=reports/latentvault/lvpri_ddxplus_K${K}_lam${LAM}_g${G}_s0.json
  [ -f "$out" ] && { echo "skip $c"; continue; }
  echo "[$(date +%F' '%T)] start K=$K lam=$LAM gamma=$G"
  .venv/bin/python scripts/lv_pri_train.py --ds ddxplus --K "$K" --lam "$LAM" --gamma "$G" --epochs 2 \
    > "runs/lv/pri/ddxplus_K${K}_lam${LAM}_g${G}.log" 2>&1
  echo "[$(date +%F' '%T)] done $c: $(grep -o '"test_mc1": [0-9.]*' "$out" 2>/dev/null)"
done
