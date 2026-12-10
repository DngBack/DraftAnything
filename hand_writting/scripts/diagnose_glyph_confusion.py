"""Diagnose why some high-cosine Vietnamese glyph pairs are confused by G and others are not.

Parts
  A  static: UniFont bitmaps, rank of the glyph matrix, Linear embedding (raw/centered), ||delta e||
  B  inside G: final decoder state of the target position, cross-attention divergence, output pixels
  C  generated-image OCR (frozen supervisor, proxy label for "generated correctly")
  D  supervisor OCR on real validation images + character exposure (train / HAT transcripts)
Outputs JSON/CSV under --output. Read-only on checkpoints and data.
"""
import argparse, csv, difflib, json, os, re, sys, unicodedata as ud
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'VATr-pp'))
sys.path.insert(0, str(ROOT / 'scripts'))

EXTRA = [('È', 'Ê'), ('Ẻ', 'Ế'), ('Ễ', 'Ể'), ('Ễ', 'Ệ'), ('Ể', 'Ế'), ('È', 'É'), ('Ẽ', 'Ễ'), ('Ê', 'Ề'),
         ('è', 'ê'), ('ẻ', 'ế'), ('ễ', 'ể'), ('ễ', 'ệ'), ('ể', 'ế'), ('ẽ', 'ễ'),
         ('Ỗ', 'Ổ'), ('Ẫ', 'Ẩ'), ('Ữ', 'Ử'), ('Ỡ', 'Ở'), ('ỗ', 'ổ'), ('ẫ', 'ẩ')]


def cos(a, b):
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))


def js(p, q, eps=1e-12):
    p, q = p + eps, q + eps
    p, q = p / p.sum(), q / q.sum()
    m = (p + q) / 2
    return float(.5 * (p * np.log(p / m)).sum() + .5 * (q * np.log(q / m)).sum())


def auroc(score, label):
    """P(score of positive > score of negative); ties count half."""
    pos = [s for s, l in zip(score, label) if l]; neg = [s for s, l in zip(score, label) if not l]
    if not pos or not neg: return None
    return float(np.mean([(p > n) + .5 * (p == n) for p in pos for n in neg]))


def spearman(x, y):
    from scipy.stats import spearmanr
    r = spearmanr(x, y); return float(r.correlation), float(r.pvalue)


def target_read(pred, word, k):
    """Character OCR read at target position k (via alignment), '' if deleted."""
    sm = difflib.SequenceMatcher(a=word, b=pred, autojunk=False)
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if i1 <= k < i2:
            if tag == 'equal': return pred[j1 + k - i1]
            if tag == 'replace':
                off = k - i1
                return pred[j1 + off] if j1 + off < j2 else ''
            return ''
    return ''


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--checkpoint', type=Path, default=ROOT / 'VATr-pp/runs/weights_upload_261114/component_176500_generator.pth')
    p.add_argument('--ocr', type=Path, default=ROOT / 'VATr-pp/runs/weights_upload_261114/benchmark_ocr.pth')
    p.add_argument('--writers', type=int, nargs='+', default=[35, 38, 111, 113, 58, 86, 151, 233])
    p.add_argument('--device', default='cuda')
    args = p.parse_args(); out = args.output.resolve(); out.mkdir(parents=True, exist_ok=True)

    import torch
    from data.vietnamese import load_manifest, PackedH5, collate
    from models.model import Generator
    from models.OCR_network import CRNN, strLabelConverter
    from train_vietnamese import model_args, seed_all, decoded
    from generate_high_cosine_cases import contexts_for
    os.chdir(ROOT / 'VATr-pp'); seed_all(742); torch.set_num_threads(8)

    state = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
    manifest = load_manifest(Path(state['config']['manifest']), verify_sources=False)
    alphabet = state['alphabet']; assert alphabet == manifest['alphabet']
    cfg = model_args(manifest, args.device, not state['config']['legacy_generator_layout'])
    cfg.correct_style_layout = not state['config']['legacy_generator_layout']
    G = Generator(cfg).to(args.device).eval(); G.load_state_dict(state['model']['G'], strict=True)
    ocr = CRNN(cfg).to(args.device).eval(); ocr.load_state_dict(torch.load(args.ocr, map_location='cpu', weights_only=True))
    conv = strLabelConverter(alphabet)
    idx = {c: i + 1 for i, c in enumerate(alphabet)}  # 0 is padding in symbols

    # ---------------- A: static ----------------
    X = G.query_embed.symbols_repr.detach().cpu().numpy().astype(np.float64)  # (V+1, 256), row 0 = pad
    W = G.query_embed.linear.weight.detach().cpu().numpy().astype(np.float64)
    b = G.query_embed.linear.bias.detach().cpu().numpy().astype(np.float64)
    E = X @ W.T + b
    Xg = X[1:]; Eg = E[1:]
    rank = int(np.linalg.matrix_rank(Xg)); rank_aff = int(np.linalg.matrix_rank(np.c_[Xg, np.ones(len(Xg))]))
    uniq = len({r.tobytes() for r in Xg})
    sv = np.linalg.svd(W, compute_uv=False)
    Ec = Eg - Eg.mean(0)
    static = dict(n_symbols=len(Xg), unique_bitmaps=uniq, rank_glyph_matrix=rank, affine_rank=rank_aff,
                  input_dim=X.shape[1], W_singular_max=float(sv[0]), W_singular_min=float(sv[-1]),
                  W_singular_median=float(np.median(sv)), bias_norm=float(np.linalg.norm(b)),
                  mean_embedding_norm=float(np.linalg.norm(Eg, axis=1).mean()),
                  norm_of_mean_embedding=float(np.linalg.norm(Eg.mean(0))))
    # Gain of W on bitmap differences vs on whole bitmaps.
    vowels = [c for c in alphabet if ud.normalize('NFD', c.lower())[0] in 'aeiouy']

    def emb(c): return Eg[idx[c] - 1]
    def embc(c): return Ec[idx[c] - 1]
    def bit(c): return Xg[idx[c] - 1]

    # Reference scale: same-mark different-base pairs, e.g. a/o, e/o
    base_pairs = [('a', 'o'), ('e', 'o'), ('a', 'e'), ('u', 'o'), ('A', 'O'), ('E', 'O'), ('A', 'E'), ('U', 'O'), ('n', 'h'), ('c', 'e')]
    base_de = [float(np.linalg.norm(emb(x) - emb(y))) for x, y in base_pairs]
    static['ref_delta_e_base_letters_median'] = float(np.median(base_de))

    cases = json.loads((ROOT / 'artifacts/unifont_high_cosine_generation/cases.json').read_text())
    corpus = (ROOT / 'VATr-pp/files/vietnamese/corpus.txt').read_text()
    words = Counter(ud.normalize('NFC', w) for w in re.findall(r'[^\W\d_]+', corpus.lower()))
    have = {(c['a'], c['b']) for c in cases}
    extra = []
    for a, bb in EXTRA:
        if (a, bb) in have or (bb, a) in have: continue
        try: ctx = contexts_for(a, bb, words, set())
        except ValueError: ctx = []
        extra.append(dict(id=f'extra_U{ord(a):04X}_U{ord(bb):04X}', group='extra', a=a, b=bb,
                          cosine_by_resolution={'16': cos(bit(a), bit(bb))}, contexts=ctx))
    pairs = [dict(c, source='cos>0.9') for c in cases] + [dict(c, source='user-cited') for c in extra]

    # ---------------- D (part): exposure counts ----------------
    ds_all = PackedH5(manifest, 'train', style=False)
    lab = ds_all.labels
    cnt_train = Counter(''.join(lab[i] for i in manifest['indices']['train']))
    cnt_hat = Counter(''.join(lab[i] for i in manifest['indices']['hat_ocr']))
    cnt_val = Counter(''.join(lab[i] for i in manifest['indices']['val']))

    # ---------------- B/C: inside G ----------------
    attn_store = []
    hooks = [l.multihead_attn.register_forward_hook(lambda m, i, o: attn_store.append(o[1].detach())) for l in G.decoder.layers]
    val_style = PackedH5(manifest, 'val', style=True, num_examples=state['config']['num_examples'])
    styles = []
    for w in args.writers:
        cand = [k for k, i in enumerate(val_style.indices) if int(val_style.writers[i]) == w]
        if not cand: continue
        seed_all(742); item = val_style[cand[0]]
        styles.append((w, item['style'].unsqueeze(0).to(args.device)))
    cache = {}

    @torch.inference_mode()
    def run(word, si):
        key = (word, si)
        if key in cache: return cache[key]
        mem = memories[si]
        q, _, _ = conv.encode([word]); q = q.to(args.device)
        attn_store.clear()
        qe = G.query_embed(q)
        if G.args.query_position: qe = qe + G.pos_encoder(qe)
        qe = qe.permute(1, 0, 2)
        hs = G.decoder(torch.zeros_like(qe), mem, query_pos=qe, tgt_key_padding_mask=q.eq(0))
        h_last = hs.transpose(1, 2)[-1][0].float().cpu().numpy()          # (T,512)
        attn = [a[0].float().cpu().numpy() for a in attn_store]            # layers x (T, S)
        img = G.generate(mem, q)[0, 0].clamp(-1, 1).float().cpu().numpy()  # (32, 16T)
        x = torch.from_numpy(img)[None, None].to(args.device)
        pred = decoded(ocr(x), torch.tensor([img.shape[1]]), alphabet)[0]
        cache[key] = (h_last, attn, img, pred); return cache[key]

    with torch.inference_mode():
        memories = [G.compute_style(s) for _, s in styles]

    rows = []
    for pr in pairs:
        a, bb = pr['a'], pr['b']
        samples = [dict(a=a, b=bb, target_index=0)] + pr['contexts']
        rec = defaultdict(list)
        for k, smp in enumerate(samples):
            t = smp['target_index']
            for si in range(len(styles)):
                ha, aa, ia, pa = run(smp['a'], si); hb, ab, ib, pb = run(smp['b'], si)
                rec['h_cos'].append(cos(ha[t], hb[t]))
                rec['h_dist_rel'].append(float(np.linalg.norm(ha[t] - hb[t]) / np.linalg.norm(ha[t])))
                rec['attn_js_l1'].append(js(aa[0][t], ab[0][t])); rec['attn_js_last'].append(js(aa[-1][t], ab[-1][t]))
                col = slice(16 * t, 16 * t + 16)
                rec['img_diff'].append(float(np.abs(ia[:, col] - ib[:, col]).mean() / 2))
                rec['img_diff_top'].append(float(np.abs(ia[:11, col] - ib[:11, col]).mean() / 2))
                rec['img_diff_rest'].append(float(np.abs(ia[11:, col] - ib[11:, col]).mean() / 2))
                ra, rb = target_read(pa, smp['a'], t), target_read(pb, smp['b'], t)
                ctx = 'iso' if k == 0 else 'word'
                rec[f'ok_a_{ctx}'].append(ra == a if k == 0 else ra == smp['a'][t]); rec[f'ok_b_{ctx}'].append(rb == bb if k == 0 else rb == smp['b'][t])
                tgt_a, tgt_b = (a, bb) if k == 0 else (smp['a'][t], smp['b'][t])
                rec['swap'].append((ra == tgt_b) or (rb == tgt_a))
                rec['collapse'].append(ra == rb)
                rec['reads'].append(f'{tgt_a}->{ra or "∅"}|{tgt_b}->{rb or "∅"}')
        ea, eb = emb(a), emb(bb)
        d = bit(a) - bit(bb)
        row = dict(id=pr['id'], source=pr['source'], group=pr['group'], a=a, b=bb, case=('upper' if a.isupper() else 'lower'),
                   cos_bitmap=cos(bit(a), bit(bb)), ink_a=int(bit(a).sum()), ink_b=int(bit(bb).sum()),
                   hamming=int(np.abs(d).sum()), cos_emb=cos(ea, eb), cos_emb_nobias=cos(ea - b, eb - b),
                   cos_emb_centered=cos(embc(a), embc(bb)), delta_e=float(np.linalg.norm(ea - eb)),
                   delta_e_rel_base=float(np.linalg.norm(ea - eb) / static['ref_delta_e_base_letters_median']),
                   gain_W_on_delta=float(np.linalg.norm(W @ d) / np.linalg.norm(d)),
                   train_a=cnt_train[a], train_b=cnt_train[bb], hat_a=cnt_hat[a], hat_b=cnt_hat[bb],
                   train_min=min(cnt_train[a], cnt_train[bb]), exposure_min=min(cnt_train[a] + cnt_hat[a], cnt_train[bb] + cnt_hat[bb]))
        for key in ('h_cos', 'h_dist_rel', 'attn_js_l1', 'attn_js_last', 'img_diff', 'img_diff_top', 'img_diff_rest'):
            row[key] = float(np.mean(rec[key]))
        for key in ('ok_a_iso', 'ok_b_iso', 'ok_a_word', 'ok_b_word', 'swap', 'collapse'):
            row[key] = float(np.mean(rec[key])) if rec[key] else None
        row['acc_word'] = (row['ok_a_word'] + row['ok_b_word']) / 2 if row['ok_a_word'] is not None else None
        row['acc_iso'] = (row['ok_a_iso'] + row['ok_b_iso']) / 2
        row['top_reads'] = '; '.join(f'{r}×{n}' for r, n in Counter(rec['reads']).most_common(3))
        rows.append(row)
    for h in hooks: h.remove()

    # ---------------- D: supervisor OCR on real validation images ----------------
    val = PackedH5(manifest, 'val', style=False)
    hit, tot, conf = Counter(), Counter(), defaultdict(Counter)
    loader = torch.utils.data.DataLoader(val, batch_size=128, collate_fn=collate, num_workers=4)
    with torch.inference_mode():
        for batch in loader:
            preds = decoded(ocr(batch['img'].to(args.device)), batch['widths'], alphabet)
            for word, pred in zip(batch['label'], preds):
                for k, c in enumerate(word):
                    r = target_read(pred, word, k); tot[c] += 1; hit[c] += (r == c); conf[c][r or '∅'] += 1
    real_ocr = {c: dict(n=tot[c], recall=hit[c] / tot[c], top=[(r, n) for r, n in conf[c].most_common(4)]) for c in tot}
    for row in rows:
        for s in ('a', 'b'):
            c = row[s]; row[f'real_ocr_recall_{s}'] = real_ocr[c]['recall'] if c in real_ocr else None; row[f'real_n_{s}'] = tot[c]

    # ---------------- correlations ----------------
    main_rows = [r for r in rows if r['source'] == 'cos>0.9' and r['acc_word'] is not None]
    fail = [r['acc_word'] < .75 for r in main_rows]
    feats = ['cos_bitmap', 'hamming', 'cos_emb', 'cos_emb_centered', 'delta_e', 'train_min', 'exposure_min',
             'h_cos', 'attn_js_l1', 'attn_js_last', 'img_diff', 'img_diff_top']
    corr = {}
    for f in feats:
        xs = [r[f] for r in main_rows]
        rho, pv = spearman(xs, [r['acc_word'] for r in main_rows])
        corr[f] = dict(spearman_vs_word_acc=rho, p=pv, auroc_predict_failure=auroc(xs, fail))
    summary = dict(static=static, n_pairs=len(rows), n_main=len(main_rows), n_fail_main=int(sum(fail)),
                   styles=[w for w, _ in styles], correlations=corr,
                   by_case={cs: dict(n=len(g), acc_word=float(np.mean([r['acc_word'] for r in g])),
                                     acc_iso=float(np.mean([r['acc_iso'] for r in g])),
                                     h_cos=float(np.mean([r['h_cos'] for r in g])),
                                     cos_bitmap=float(np.mean([r['cos_bitmap'] for r in g])),
                                     exposure_min_median=float(np.median([r['exposure_min'] for r in g])))
                            for cs in ('upper', 'lower') for g in [[r for r in main_rows if r['case'] == cs]] if g},
                   real_ocr=real_ocr,
                   exposure={c: dict(train=cnt_train[c], hat=cnt_hat[c], val=cnt_val[c]) for c in alphabet})
    (out / 'summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=1))
    with (out / 'pairs.csv').open('w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    # keep a few generated strips for the report
    from PIL import Image
    (out / 'strips').mkdir(exist_ok=True)
    for pr in pairs:
        if pr['source'] != 'user-cited' and pr['a'] not in 'âaÂAêÊ': continue
        samples = [dict(a=pr['a'], b=pr['b'])] + pr['contexts']
        tiles = []
        for smp in samples:
            for wd in (smp['a'], smp['b']):
                img = ((cache[(wd, 0)][2] + 1) * 127.5).astype('uint8'); tiles.append(img)
        h = 32; wmax = max(t.shape[1] for t in tiles)
        canvas = np.full((len(tiles) * (h + 4), wmax), 255, np.uint8)
        for k, t in enumerate(tiles): canvas[k * (h + 4):k * (h + 4) + h, :t.shape[1]] = t
        Image.fromarray(canvas).resize((wmax * 4, canvas.shape[0] * 4), Image.NEAREST).save(out / 'strips' / f'{pr["id"]}.png')
    print(json.dumps({k: v for k, v in summary.items() if k not in ('real_ocr', 'exposure')}, ensure_ascii=False, indent=1))


if __name__ == '__main__':
    main()
