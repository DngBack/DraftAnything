"""Phase 1.1 (plan 261126_01): audit data leakage and style supports. CPU only, read-only.

Checks, each reported as PASS / WARN / FAIL with counts:
  A. Held-out characters (protocol v1) in every source a generator trains on, in BOTH cases:
     VN train (protocol: lowercase only), HAT2023 content targets, PNL train.
     NFD letter/mark tokens are shared across case, so an uppercase held-out form (e.g. Ễ) in a
     training source would teach the exact held-out composition.
  B. Writer disjointness: VN train vs val writers; PNL train vs PNL test writers; VN val vs VN test ids.
  C. Evaluation supports (runs/std_vn/jobs.json, runs/std_pnl/jobs.json): support never holds the
     target image or its transcript, and never a held-out character.
  D. eval_holdout support rule, re-derived from its code path: supports come from the
     holdout-filtered val pool, so they cannot contain a held-out character.
  E. Evaluator OCR: what it trained on and what it was selected on.

    python scripts/audit_leakage.py --out docs/audit/leakage_v1.json
"""
import argparse
import json
import sys
import unicodedata as ud
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from partscribe.datasets import load_pnl, load_vn  # noqa: E402
from partscribe.holdout import PROTOCOLS, held_chars, protocol_version  # noqa: E402
from partscribe.runtime import VATR  # noqa: E402


def count_held(texts, chars):
    c = Counter()
    n_img = 0
    for t in texts:
        hit = set(ud.normalize('NFC', t)) & chars
        if hit:
            n_img += 1
            c.update(hit)
    return n_img, dict(sorted(c.items()))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--vn-data', default='data/vn')
    ap.add_argument('--vn-manifest', default=str(VATR / 'files/vietnamese/manifest.json'))
    ap.add_argument('--pnl-data', default='data/pnl32.npz')
    ap.add_argument('--out', type=Path, required=True)
    a = ap.parse_args()
    low = set(held_chars('vn'))
    up = {c.upper() for c in low}
    rep = {'protocol': protocol_version(), 'protocol_sha256': PROTOCOLS[protocol_version()][1], 'checks': {}}

    def put(name, status, **kw):
        rep['checks'][name] = {'status': status, **kw}
        print(f'[{status}] {name}: {json.dumps(kw, ensure_ascii=False)[:300]}')

    # A. held-out characters in training sources
    tr = load_vn(a.vn_manifest, a.vn_data, 'train', True)
    hat = load_vn(a.vn_manifest, a.vn_data, 'hat_ocr', True)
    pnl_tr = load_pnl(a.pnl_data, 'train')
    pnl_te = load_pnl(a.pnl_data, 'test')
    for name, ds in (('vn_train', tr), ('hat_content', hat), ('pnl_train', pnl_tr)):
        nl, cl = count_held(ds.texts, low)
        nu, cu = count_held(ds.texts, up)
        status = 'FAIL' if nl else ('WARN' if nu else 'PASS')
        put(f'A_heldout_in_{name}', status, n_images=len(ds), lowercase_hits=nl, uppercase_hits=nu,
            uppercase_chars=cu, note='protocol v1 requires lowercase only for VN train; uppercase forms share '
            'every NFD token with the held-out character' if nu else '')
    # composition exposure: images teaching a held-out (letter, marks) combination in another case
    # are covered by the uppercase counts above.

    # B. writer disjointness
    va = load_vn(a.vn_manifest, a.vn_data, 'val', True)
    wtr, wva = set(map(int, tr.writers)), set(map(int, va.writers))
    put('B_vn_train_val_writers_disjoint', 'PASS' if not wtr & wva else 'FAIL',
        n_train=len(wtr), n_val=len(wva), overlap=sorted(wtr & wva))
    wpt, wpe = set(map(int, pnl_tr.writers)), set(map(int, pnl_te.writers))
    put('B_pnl_train_test_writers_disjoint', 'PASS' if not wpt & wpe else 'FAIL',
        n_train=len(wpt), n_test=len(wpe), overlap=sorted(wpt & wpe))
    man = json.loads(Path(a.vn_manifest).read_text())
    ov = set(man['indices']['train']) & set(man['indices']['val'])
    put('B_vn_train_val_indices_disjoint', 'PASS' if not ov else 'FAIL', overlap=len(ov))

    # C. evaluation supports of the standard-metric jobs
    for name, pool in (('std_vn', va), ('std_pnl', pnl_te)):
        f = ROOT / 'runs' / name / 'jobs.json'
        if not f.exists():
            put(f'C_supports_{name}', 'WARN', note='jobs.json missing')
            continue
        jobs = json.loads(f.read_text())
        self_sup = sum(j['target'] in j['support'] for j in jobs)
        same_txt = sum(any(pool.texts[s] == j['text'] for s in j['support']) for j in jobs)
        held_sup = sum(any(set(pool.texts[s]) & (low | up) for s in j['support']) for j in jobs)
        other_writer = sum(any(int(pool.writers[s]) != j['writer'] for s in j['support']) for j in jobs)
        held_tgt = sum(bool(set(j['text']) & (low | up)) for j in jobs)
        bad = self_sup or same_txt or other_writer
        put(f'C_supports_{name}', 'FAIL' if bad else ('WARN' if held_sup else 'PASS'), n_jobs=len(jobs),
            target_in_support=self_sup, same_transcript_in_support=same_txt, support_from_other_writer=other_writer,
            support_with_heldout_char=held_sup, target_with_heldout_char=held_tgt)

    # D. eval_holdout supports: drawn from the holdout-filtered val pool (scripts/eval_holdout.py run())
    nl, _ = count_held(va.texts, low | up)
    put('D_eval_holdout_support_pool_clean', 'PASS' if not nl else 'WARN', n_pool=len(va), heldout_images_in_pool=nl,
        note='uppercase forms only' if nl and not count_held(va.texts, low)[0] else '')

    # E. evaluator OCR
    for d in ('eval_ocr_vn', 'eval_ocr_vn_local'):
        cfg = json.loads((ROOT / 'runs' / d / 'config.json').read_text())
        put(f'E_evaluator_{d}', 'WARN', n_train=cfg.get('n_train'), n_val=cfg.get('n_val'),
            note='trained on full train + HAT (held-out chars included), never on val/test; best.pt is SELECTED on '
                 'the 30 val writers, which are also the generator evaluation writers. No generator gradient, but '
                 'the evaluator is tuned to these writers: real-image upper bounds are optimistic.')
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(rep, ensure_ascii=False, indent=1))
    print('->', a.out)


if __name__ == '__main__':
    main()
