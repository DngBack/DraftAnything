"""Score the mixed blind grading of PartScribe v2 300k (before PNL) and v3 350k (after PNL) on benchmark v2,
paired with VATr++ step0/step100k; also re-scores the earlier separate v3 grading for a grader-consistency check."""
import json, sys, unicodedata
from pathlib import Path
import numpy as np, torch
from PIL import Image, ImageDraw, ImageFont
VATR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(VATR))
from scripts.claude_blind_grading_score import stats, boot, ed
from train_vietnamese import CRNN, load_manifest, model_args, decoded

OUT = VATR/'runs/partscribe_v2_vs_v3_benchmark_v2_261125'
V2 = VATR/'runs/claude_blind_grading_v2_261125'
OLD = VATR/'runs/partscribe_benchmark_v2_261125'
FONT = '/opt/conda/fonts/DejaVuSans.ttf'
SRC = ('step0', 'step100k', 'v2_300k', 'v3_350k')
LABEL = {'step0': 'VATr++ bước 0 (trước PNL)', 'step100k': 'VATr++ bước 100k (sau PNL)',
         'v2_300k': 'PartScribe v2 300k (trước PNL)', 'v3_350k': 'PartScribe v3 350k (sau PNL)'}

def main():
    key = {k['id']: k for k in json.loads((OUT/'KEY_DO_NOT_OPEN_UNTIL_GRADED.json').read_text())}
    for line in (OUT/'transcripts.tsv').read_text(encoding='utf-8').splitlines():
        i, t = line.split('\t'); key[int(i)]['claude_cased'] = unicodedata.normalize('NFC', t.strip())
    man = load_manifest(Path('/home/giaphk/SpiS-GAN/data/VNOnDB_ViHTGen_HAT2023_PNL_v1.0/manifest.json'))
    ocr = CRNN(model_args(man, 'cpu', False)).eval()
    ocr.load_state_dict(torch.load(VATR/'runs/component176500_pnl_bs8_img50_query50_100000steps/train/benchmark_ocr.pth', map_location='cpu', weights_only=True))
    ps = list(key.values())
    for r in ps:
        r['claude'] = r['claude_cased'].upper()
        im = Image.open(OUT/'crops'/f"{r['id']}.png").convert('L').resize((16*len(r['reference']), 32), Image.Resampling.BICUBIC)
        with torch.no_grad():
            r['ocr'] = decoded(ocr(torch.tensor(np.asarray(im, dtype=np.float32)/127.5-1)[None, None]), [16*len(r['reference'])], man['alphabet'])[0].upper()
    pair = {}
    for r in json.loads((V2/'graded_rows.json').read_text(encoding='utf-8')) + ps:
        pair.setdefault((r['part'], r['reference']), {})[r['source']] = r
    valid = lambda d: d['step0']['valid']
    ex = lambda rs: sum(r['claude'] == r['reference'] for r in rs)/len(rs)
    cer = lambda rs: sum(ed(r['reference'], r['claude']) for r in rs)/sum(len(r['reference']) for r in rs)
    subsets = {'clean': lambda d: valid(d), 'clean_pseudo': lambda d: valid(d) and d['step0']['part'] == 'pseudo',
               'clean_real': lambda d: valid(d) and d['step0']['part'] == 'real_unseen', 'all': lambda d: True,
               'clean_zero_shot_for_partscribe': lambda d: valid(d) and d['v3_350k']['zero_shot_for_partscribe']}
    res = {}
    for name, f in subsets.items():
        ks = [k for k, d in pair.items() if f(d)]
        res[name] = {'n': len(ks)}
        for s in SRC:
            rs = [pair[k][s] for k in ks]; c = stats(rs, 'claude'); o = stats(rs, 'ocr')
            res[name][s] = dict(claude_exact=c['exact'], claude_cer=c['cer'], claude_accented=c['accented_char_acc'], claude_groups=c['groups'],
                                ocr_exact=o['exact'], ocr_accented=o['accented_char_acc'])
        for a_, b_ in (('v2_300k', 'v3_350k'), ('step100k', 'v2_300k'), ('step100k', 'v3_350k'), ('step0', 'v2_300k')):
            A = {k: pair[k][a_] for k in ks}; B = {k: pair[k][b_] for k in ks}
            res[name][f'{b_}_minus_{a_}'] = {'exact': ex(B.values())-ex(A.values()), 'exact_95ci': boot(A, B, ex),
                                             'cer': cer(B.values())-cer(A.values()), 'cer_95ci': boot(A, B, cer)}
    # grader consistency: same v3 crops graded twice (separate run vs this mixed run)
    old = {(r['part'], r['reference']): r for r in json.loads((OLD/'graded_rows.json').read_text(encoding='utf-8'))}
    same = [(old[k]['claude'], pair[k]['v3_350k']['claude']) for k in pair]
    res['grader_consistency_v3'] = {'identical_reading': sum(a == b for a, b in same)/len(same),
                                    'exact_first_pass_clean': ex([old[k] for k in pair if valid(pair[k])]),
                                    'exact_second_pass_clean': res['clean']['v3_350k']['claude_exact']}
    (OUT/'scores.json').write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding='utf-8')
    (OUT/'graded_rows.json').write_text(json.dumps(ps, ensure_ascii=False, indent=1), encoding='utf-8')
    # contact sheet
    order = sorted(pair, key=lambda k: (not valid(pair[k]), k[0] != 'pseudo', k[1]))
    f, fb, fs = ImageFont.truetype(FONT, 20), ImageFont.truetype(FONT, 20), ImageFont.truetype(FONT, 14)
    W_ref, W_img, W_txt, H = 260, 300, 180, 84
    cols = [('Transcript dùng để sinh', W_ref)] + [(LABEL[s], W_img+W_txt) for s in SRC]
    width, per = sum(w for _, w in cols), 25
    (OUT/'contact_sheet').mkdir(exist_ok=True)
    pages = [order[i:i+per] for i in range(0, len(order), per)]
    base = {'step0': V2, 'step100k': V2, 'v2_300k': OUT, 'v3_350k': OUT}
    for p, ks in enumerate(pages, 1):
        sh = Image.new('RGB', (width, 70+H*len(ks)), 'white'); d = ImageDraw.Draw(sh)
        d.text((8, 6), f'Benchmark v2 — trang {p}/{len(pages)} · ảnh sinh + Claude đọc (xanh đúng, đỏ sai; không phân biệt hoa/thường)', fill='black', font=f)
        x = 0
        for n, w in cols: d.text((x+8, 40), n, fill='black', font=fs); x += w
        for i, k in enumerate(ks):
            y = 70+i*H; dd = pair[k]
            d.line([(0, y), (width, y)], fill=(200, 200, 200)); d.text((8, y+8), k[1], fill='black', font=fb)
            tag = ('âm tiết giả' if k[0] == 'pseudo' else 'từ thật') + f" · writer {dd['step0']['writer']}"
            if dd['v3_350k']['zero_shot_for_partscribe']: tag += ' · zero-shot PS'
            d.text((8, y+36), tag, fill=(110, 110, 110), font=fs)
            if not valid(dd): d.text((8, y+56), 'KHÔNG HỢP LỆ', fill=(200, 0, 0), font=fs)
            x = W_ref
            for s in SRC:
                r = dd[s]; im = Image.open(base[s]/'crops'/f"{r['id']}.png").convert('L')
                im = im.resize((max(1, int(im.width*64/im.height)), 64), Image.Resampling.BICUBIC)
                if im.width > W_img-10: im = im.resize((W_img-10, 64), Image.Resampling.BICUBIC)
                sh.paste(im.convert('RGB'), (x+5, y+10)); x += W_img
                d.text((x+4, y+26), r.get('claude_cased', r['claude']), fill=(0, 125, 0) if r['claude'] == r['reference'] else (200, 0, 0), font=fb); x += W_txt
        sh.save(OUT/'contact_sheet'/f'contact_{p:02d}.png')
    for n in ('clean', 'clean_pseudo', 'clean_real', 'all', 'clean_zero_shot_for_partscribe'):
        print(n, res[n]['n'], {s: (round(res[n][s]['claude_exact'], 3), round(res[n][s]['claude_cer'], 3), round(res[n][s]['claude_accented'], 3), round(res[n][s]['ocr_exact'], 3)) for s in SRC})
        print('   ', {k: (round(v['exact'], 3), [round(x, 3) for x in v['exact_95ci']]) for k, v in res[n].items() if 'minus' in k})
    print('groups clean', json.dumps({s: res['clean'][s]['claude_groups'] for s in SRC}, ensure_ascii=False))
    print('grader consistency', res['grader_consistency_v3'], 'pages', len(pages))

if __name__ == '__main__':
    main()
