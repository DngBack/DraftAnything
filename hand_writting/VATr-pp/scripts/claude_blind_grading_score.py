"""Score blind transcriptions against the key; compare with the frozen-OCR proxy on the same images."""
import json, random, sys, unicodedata
from collections import Counter, defaultdict
from pathlib import Path
REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from util.vietnamese_uppercase import align_errors, char_group, is_upper_accented

def ed(a, b):
    d = list(range(len(b)+1))
    for i, ca in enumerate(a, 1):
        p, d[0] = d[0], i
        for j, cb in enumerate(b, 1):
            p, d[j] = d[j], min(d[j]+1, d[j-1]+1, p+(ca != cb))
    return d[-1]
base = lambda s: ''.join(c for c in unicodedata.normalize('NFD', s) if not unicodedata.combining(c)).replace('Đ', 'D')

def stats(rows, field):
    n = len(rows); chars = sum(len(r['reference']) for r in rows)
    out = dict(n=n, exact=sum(r[field] == r['reference'] for r in rows)/n,
               cer=sum(ed(r['reference'], r[field]) for r in rows)/chars,
               cer_no_diacritics=sum(ed(base(r['reference']), base(r[field])) for r in rows)/chars)
    pc, sib = Counter(), Counter()
    for r in rows:
        for ref_c, ok, hyp_c in align_errors(r['reference'], r[field]):
            if is_upper_accented(ref_c):
                pc['n'] += 1; pc['ok'] += ok
                g = char_group(ref_c); pc[g+'_n'] += 1; pc[g+'_ok'] += ok
                if not ok:
                    sib['same_base_wrong_mark' if hyp_c and hyp_c != '?' and base(hyp_c) == base(ref_c) else ('unreadable' if hyp_c in ('?', '') else 'other_letter')] += 1
    out['accented_char_acc'] = pc['ok']/pc['n'] if pc['n'] else None
    out['groups'] = {g: (round(pc[g+'_ok']/pc[g+'_n'], 3), pc[g+'_n']) for g in ('single_tone', 'y_i_tone', 'stacked', 'modifier') if pc[g+'_n']}
    out['accented_errors'] = dict(sib)
    return out

def boot(a, b, f, B=5000, seed=0):
    """paired bootstrap over (word, writer) of f(step100k) - f(step0)."""
    rng = random.Random(seed); keys = list(a); diffs = []
    for _ in range(B):
        s = [rng.choice(keys) for _ in keys]
        diffs.append(f([b[k] for k in s]) - f([a[k] for k in s]))
    diffs.sort(); return diffs[int(.025*B)], diffs[int(.975*B)]

def main(out):
    key = {k['id']: k for k in json.loads((out/'KEY_DO_NOT_OPEN_UNTIL_GRADED.json').read_text())}
    for line in (out/'transcripts.tsv').read_text(encoding='utf-8').splitlines():
        i, t = line.split('\t'); key[int(i)]['claude'] = unicodedata.normalize('NFC', t.strip())
    run = REPO/'runs/component176500_pnl_bs8_img50_query50_100000steps/train/uppercase'
    ocr = {}
    for tag, f in [('step0', 'benchmark_000000.json'), ('step100k', 'benchmark_100000.json')]:
        for p in json.loads((run/f).read_text())['predictions']: ocr[tag, p['writer'], p['reference']] = p['prediction'].upper()
    rows = list(key.values())
    for r in rows:
        r['reference'] = unicodedata.normalize('NFC', r['reference'])
        if r['source'] != 'real_pnl': r['ocr'] = ocr[r['source'], r['writer'], r['reference']]
    res = {}
    for src in ('real_pnl', 'step0', 'step100k'):
        sub = [r for r in rows if r['source'] == src]
        res[src] = {'claude': stats(sub, 'claude')}
        if src != 'real_pnl':
            res[src]['ocr_proxy'] = stats(sub, 'ocr')
            for seen in (True, False):
                ss = [r for r in sub if r['seen_in_pnl'] == seen]
                res[src][f"{'seen' if seen else 'unseen'}_in_pnl"] = {'claude': stats(ss, 'claude'), 'ocr_proxy': stats(ss, 'ocr')}
            res[src]['claude_vs_ocr_agree_exact'] = sum(r['claude'] == r['ocr'] for r in sub)/len(sub)
    a = {(r['writer'], r['reference']): r for r in rows if r['source'] == 'step0'}
    b = {(r['writer'], r['reference']): r for r in rows if r['source'] == 'step100k'}
    ex = lambda rs: sum(r['claude'] == r['reference'] for r in rs)/len(rs)
    cer = lambda rs: sum(ed(r['reference'], r['claude']) for r in rs)/sum(len(r['reference']) for r in rs)
    res['delta_step100k_minus_step0_claude'] = {'exact': ex(b.values())-ex(a.values()), 'exact_95ci': boot(a, b, ex),
                                               'cer': cer(b.values())-cer(a.values()), 'cer_95ci': boot(a, b, cer)}
    for seen in (True, False):
        aa = {k: v for k, v in a.items() if v['seen_in_pnl'] == seen}; bb = {k: b[k] for k in aa}
        res[f"delta_{'seen' if seen else 'unseen'}_claude"] = {'n_pairs': len(aa), 'exact': ex(bb.values())-ex(aa.values()), 'exact_95ci': boot(aa, bb, ex),
                                                                 'cer': cer(bb.values())-cer(aa.values()), 'cer_95ci': boot(aa, bb, cer)}
    res['n_words_seen_in_pnl'] = len({r['reference'] for r in rows if r['source'] == 'step0' and r['seen_in_pnl']})
    res['n_words_total'] = len({r['reference'] for r in rows if r['source'] == 'step0'})
    (out/'scores.json').write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding='utf-8')
    (out/'graded_rows.json').write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding='utf-8')
    print(json.dumps(res, ensure_ascii=False, indent=1))

if __name__ == '__main__':
    main(Path(sys.argv[1]))
