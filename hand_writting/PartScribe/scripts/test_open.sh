#!/usr/bin/env bash
# Plan 261126_01 §5.11: open the sealed VN test split ONCE with the frozen configuration. Waits for §5.8b (v2 training
# seed 2). Resumable (skips finished files; a resumed run is the same single opening, not a second one).
#   setsid nohup bash scripts/test_open.sh >> runs/test_open.log 2>&1 < /dev/null &
set -uo pipefail
cd "$(dirname "$0")/.."
export PYTHONWARNINGS=ignore PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PARTSCRIBE_OPEN_TEST=1
OCR=runs/eval_ocr_vn_local/best.pt; VAE=runs/vae_vn32/final.pt
log() { echo "[$(date -u '+%F %T')] $*"; }
while pgrep -f "bash scripts/protocol_v2_seed.sh" > /dev/null; do sleep 120; done
grep -q "protocol v2 training seed 1 finished" runs/protocol_v2_seed1.log || { log "v2 seed 1 did not finish"; exit 1; }
log "opening test split (plan 01 §5.11)"
ev() {  # protocol outdir name ckpt [extra args]
  local proto=$1 d=$2 name=$3 ck=$4; shift 4
  [ -s $d/$name.json ] && return
  mkdir -p $d; log "test $proto $d/$name"
  PARTSCRIBE_PROTOCOL=$proto python scripts/eval_holdout.py run --split test --ckpt $ck --vae $VAE --ocr $OCR --pairs \
    "$@" --out $d/$name.json > $d/$name.log 2>&1 || log "FAILED $d/$name"
}
cmp() {  # protocol dir A B
  [ -s $2/$3.json ] && [ -s $2/$4.json ] && \
    PARTSCRIBE_PROTOCOL=$1 python scripts/eval_holdout.py compare $2/$3.json $2/$4.json --metric pair_ok > $2/compare_$3_vs_$4_pair_ok.json
}
for s in 0 1 2; do
  for w in raw ema; do
    flag=$([ $w = raw ] && echo --raw || true)
    d=runs/eval/test_v1/seed$s/$w
    for m in char glyph nfdsum nfd nfda2d; do ev v1 $d $m runs/gen_vn_${m}_lt/snap_100000.pt --seed $s $flag; done
    for m in glyph nfd; do ev v1 $d ${m}_t1 runs/gen_vn_${m}_lt_s1/snap_100000.pt --seed $s $flag; done
    cmp v1 $d glyph nfd; cmp v1 $d glyph_t1 nfd_t1; cmp v1 $d nfdsum nfd; cmp v1 $d nfd nfda2d; cmp v1 $d char nfd
    d=runs/eval/test_v2/seed$s/$w
    ev v2 $d nfd runs/gen_vn_nfd_v2p/snap_100000.pt --seed $s $flag
    ev v2 $d glyph runs/gen_vn_glyph_v2p/snap_100000.pt --seed $s $flag
    ev v2 $d nfd_t1 runs/gen_vn_nfd_v2p_s1/snap_100000.pt --seed $s $flag
    ev v2 $d glyph_t1 runs/gen_vn_glyph_v2p_s1/snap_100000.pt --seed $s $flag
    cmp v2 $d glyph nfd; cmp v2 $d glyph_t1 nfd_t1
  done
  d=runs/eval/test_v1/seed$s/raw
  ev v1 $d vatr ../VATr-pp/runs/protocol_v1_gan/last.pth --backend vatr --seed $s
  cmp v1 $d vatr nfd
done
for arm in none font char glyph nfd nfda2d vatr oracle; do for s in 0 1 2; do
  r=runs/rq5/${arm}_s$s
  [ -s $r/final_test.json ] && continue
  log "rq5 test $r"
  PARTSCRIBE_PROTOCOL=v1 python scripts/train_downstream_ocr.py --reeval --eval-split test --out $r > /dev/null 2>&1 || log "FAILED $r"
done; done
log "test opening finished"
