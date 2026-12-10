#!/usr/bin/env bash
# E1: reproduce PrivacyRestore with the authors' code (external/privacyrestore @ 099ee08).
#   bash scripts/lv_pr_pipeline.sh ddxplus            # all stages
#   bash scripts/lv_pr_pipeline.sh ddxplus train eval # selected stages
# Stages: acts (get_activations.py) -> bank (bankConstruction.py) -> heads (bankTopHeads.py)
#         -> train (scripts/lv_pr_train.py) -> eval (scripts/lv_pr_eval.py). Outputs: runs/lv/pr/<ds>/
set -euo pipefail
cd "$(dirname "$0")/.."
ROOT=$PWD
DS=$1; shift
STAGES=${*:-acts bank heads train eval}
case $DS in
  ddxplus) F=Pri-DDXPlus; K=175 ;;
  nlice)   F=Pri-NLICE;   K=125 ;;
  slja)    F=Pri-SLJA;    K=175 ;;
  *) echo "unknown dataset $DS"; exit 1 ;;
esac
PY=$ROOT/.venv-pr/bin/python
MODEL=$(ls -d "$HOME"/.cache/huggingface/hub/models--NousResearch--Llama-2-7b-chat-hf/snapshots/*/ | head -1)
BERT=$(ls -d "$HOME"/.cache/huggingface/hub/models--google-bert--bert-base-uncased/snapshots/*/ | head -1)
CODE=$ROOT/external/privacyrestore/PrivacyRestore/$F
DATA=$ROOT/external/privacyrestore/Datasets/${F}_dataset
RUN=$ROOT/runs/lv/pr/$DS
mkdir -p "$RUN/logs"
export CUDA_VISIBLE_DEVICES=${GPU:-0} TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1

for st in $STAGES; do
  echo "[$(date +%F' '%T)] $DS: stage $st"
  case $st in
    # D8: batched replacement of bankConstruction/get_activations.py (same output files); the original
    # needs ~3.5 h on a shared GPU because it copies all layer/MLP activations of every prompt to CPU.
    acts)  "$PY" scripts/lv_pr_acts.py --ds "$DS" --data_dir "$DATA" --out_dir "$RUN/activations" \
              --model "$MODEL" > "$RUN/logs/acts.log" 2>&1 ;;
    acts_orig) (cd "$CODE/bankConstruction" && "$PY" get_activations.py med --model_dir "$MODEL" \
              --output_activation_dir "$RUN/activations" --data_type question \
              --train_data_path "$DATA/train_finetune.json") > "$RUN/logs/acts.log" 2>&1 ;;
    # bankConstruction.py differs per dataset: DDXPlus reads *_med files (--mode med); NLICE/SLJA read unsuffixed
    # files and have no --mode (argparse would expand --mode to --model_dir); SLJA also needs --mask_evidences_list.
    bank)  for f in index.json label.npy head_wise.npy; do ln -sf "${f%.*}_med.${f##*.}" "$RUN/activations/$f"; done
           python3 scripts/lv_pr_masklist.py "$DS" "$RUN/mask_evidences.pkl"
           case $DS in
             ddxplus) EXTRA="--mode med" ;;
             nlice)   EXTRA="" ;;
             slja)    EXTRA="--mask_evidences_list $RUN/mask_evidences.pkl" ;;
           esac
           (cd "$CODE/bankConstruction" && "$PY" bankConstruction.py --model_dir "$MODEL" \
              --activations_dir "$RUN/activations" --bank_dir "$RUN/bank" $EXTRA) > "$RUN/logs/bank.log" 2>&1 ;;
    heads) python3 scripts/lv_pr_masklist.py "$DS" "$RUN/mask_evidences.pkl"
           (cd "$CODE/bankConstruction" && "$PY" bankTopHeads.py --bank_dir "$RUN/bank" \
              --mask_symptoms_path "$RUN/mask_evidences.pkl" --output_dir "$RUN/heads" \
              --model_dir "$MODEL" --num_heads "$K") > "$RUN/logs/heads.log" 2>&1 ;;
    train) "$PY" scripts/lv_pr_train.py --ds "$DS" --code_dir "$CODE" --data_dir "$DATA" --run_dir "$RUN" \
              --model "$MODEL" --bert "$BERT" ${TRAIN_ARGS:-} > "$RUN/logs/train.log" 2>&1 ;;
    eval)  "$PY" scripts/lv_pr_eval.py --ds "$DS" --code_dir "$CODE" --data_dir "$DATA" --run_dir "$RUN" \
              --model "$MODEL" --bert "$BERT" ${EVAL_ARGS:-} > "$RUN/logs/eval.log" 2>&1 ;;
    *) echo "unknown stage $st"; exit 1 ;;
  esac
done
echo "[$(date +%F' '%T)] $DS: done ($STAGES)"
