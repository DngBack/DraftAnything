"""Phase 1.4 (plan 261126_01): per-character and per-dataset breakdown of eval_holdout records. CPU only.

For every arm (records jsonl from scripts/eval_holdout.py run --pairs):
  * held-out positions: per character and per source dataset (VNOnDB writers 0-105, ViHTGen 106-294):
    n, OCR ok, pair_ok, sibling-substitution rate; real-image OCR accuracy on the same words (upper bound);
  * control positions (seen characters): per character, sorted by accuracy, so systematic misses on seen
    marks (e.g. the dot below of ạ/ộ) become visible.
Writer-bootstrap 95% CI for each held-out character.

    python scripts/per_char_report.py --records runs/eval/vn_v3_350000/char_records.jsonl \
        runs/eval/vn_v3_350000/nfd_records.jsonl --names char nfd --out docs/audit/per_char_v3_350k
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

VNONDB_LAST_WRITER = 105


def source(w):
    return 'VNOnDB' if w <= VNONDB_LAST_WRITER else 'ViHTGen'


def collect(path):
    held = defaultdict(lambda: defaultdict(lambda: np.zeros(5)))    # key -> writer -> [n, ok, pair_ok, sib, real_ok]
    ctrl = defaultdict(lambda: np.zeros(3))                          # char -> [n, ok, sib]
    for line in Path(path).read_text().splitlines():
        r = json.loads(line)
        w = r['writer']
        real = {k: p for k, p in enumerate(r['real']['pos'])}
        for k, p in enumerate(r['gen']['pos']):
            if r['kind'] == 'heldout':
                v = np.array([1, p['ok'], p.get('pair_ok', 0), p['sibling'], real[k]['ok'] if k in real else 0], float)
                for key in (p['char'], f"{p['char']}|{source(w)}", f"ALL|{source(w)}", f"{p['cat']}|{source(w)}"):
                    held[key][w] += v
            else:
                ctrl[p['char']] += np.array([1, p['ok'], p['sibling']], float)
    return held, ctrl


def boot_ci(per_writer, col, rng, n=1000):
    arr = np.array(list(per_writer.values()))
    if len(arr) < 2:
        return [None, None]
    bs = []
    for _ in range(n):
        s = arr[rng.integers(len(arr), size=len(arr))]
        bs.append(s[:, col].sum() / s[:, 0].sum())
    return [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--records', nargs='+', required=True)
    ap.add_argument('--names', nargs='+', required=True)
    ap.add_argument('--out', type=Path, required=True)
    a = ap.parse_args()
    assert len(a.records) == len(a.names)
    rng = np.random.default_rng(0)
    res, md = {}, []
    for name, path in zip(a.names, a.records):
        held, ctrl = collect(path)
        h = {}
        for key, pw in sorted(held.items()):
            t = sum(pw.values())
            h[key] = {'n': int(t[0]), 'n_writers': len(pw), 'ok': t[1] / t[0], 'pair_ok': t[2] / t[0],
                      'sibling': t[3] / t[0], 'real_ok': t[4] / t[0], 'pair_ok_ci95': boot_ci(pw, 2, rng)}
        c = {ch: {'n': int(v[0]), 'ok': v[1] / v[0], 'sibling': v[2] / v[0]} for ch, v in ctrl.items()}
        res[name] = {'heldout': h, 'control': c}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.with_suffix('.json').write_text(json.dumps(res, ensure_ascii=False, indent=1))

    keys = sorted({k for r in res.values() for k in r['heldout']}, key=lambda k: ('|' in k, k))
    md.append(f"# Per-character report\n\nSource: {', '.join(a.records)}\n")
    md.append('## Held-out positions (`pair_ok` [CI 95% theo writer] / OCR ok / sibling; real = OCR trên ảnh thật)\n')
    md.append('| Ký tự / nhóm | n | writer | ' + ' | '.join(a.names) + ' | real |')
    md.append('|---|---:|---:|' + '---|' * len(a.names) + '---:|')
    for k in keys:
        first = next(r['heldout'][k] for r in res.values() if k in r['heldout'])
        cells = []
        for n in a.names:
            v = res[n]['heldout'].get(k)
            if v is None:
                cells.append('–')
                continue
            ci = v['pair_ok_ci95']
            cis = f" [{ci[0]:.2f}..{ci[1]:.2f}]" if ci[0] is not None else ''
            cells.append(f"{v['pair_ok']:.2f}{cis} / {v['ok']:.2f} / {v['sibling']:.2f}")
        md.append(f"| {k} | {first['n']} | {first['n_writers']} | " + ' | '.join(cells) + f" | {first['real_ok']:.2f} |")
    md.append('\n## Control (ký tự đã thấy) — 25 ký tự có độ đúng thấp nhất theo nhánh cuối\n')
    last = a.names[-1]
    worst = sorted((ch for ch, v in res[last]['control'].items() if v['n'] >= 10), key=lambda ch: res[last]['control'][ch]['ok'])[:25]
    md.append('| Ký tự | n | ' + ' | '.join(f'{n} ok' for n in a.names) + ' |')
    md.append('|---|---:|' + '---:|' * len(a.names))
    for ch in worst:
        md.append(f"| {ch} | {res[last]['control'][ch]['n']} | " +
                  ' | '.join(f"{res[n]['control'].get(ch, {'ok': float('nan')})['ok']:.2f}" for n in a.names) + ' |')
    a.out.with_suffix('.md').write_text('\n'.join(md) + '\n')
    print('\n'.join(md))


if __name__ == '__main__':
    main()
