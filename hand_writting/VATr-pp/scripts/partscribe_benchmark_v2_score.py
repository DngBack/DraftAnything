"""Score PartScribe on benchmark v2 (Claude blind transcriptions + VATr++ frozen OCR as a reference), paired
against the VATr++ step0/step100k rows of the same items; contact sheet with all three."""
import json, sys, unicodedata
from pathlib import Path
import numpy as np, torch
from PIL import Image, ImageDraw, ImageFont
VATR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(VATR))
from scripts.claude_blind_grading_score import stats, boot, ed
from train_vietnamese import CRNN, load_manifest, model_args, decoded

OUT = VATR/'runs/partscribe_benchmark_v2_261125'
V2 = VATR/'runs/claude_blind_grading_v2_261125'
FONT = '/opt/conda/fonts/DejaVuSans.ttf'

def main():
    key = {k['id']: k for k in json.loads((OUT/'KEY_DO_NOT_OPEN_UNTIL_GRADED.json').read_text())}
    for line in (OUT/'transcripts.tsv').read_text(encoding='utf-8').splitlines():
        i, t = line.split('\t'); key[int(i)]['claude_cased'] = unicodedata.normalize('NFC', t.strip())
    man = load_manifest(Path('/home/giaphk/SpiS-GAN/data/VNOnDB_ViHTGen_HAT2023_PNL_v1.0/manifest.json'))
    ocr = CRNN(model_args(man, 'cpu', False)).eval()
    ocr.load_state_dict(torch.load(VATR/'runs/component176500_pnl_bs8_img50_query50_100000steps/train/benchmark_ocr.pth', map_location='cpu', weights_only=True))
    ps = list(key.values())
    for r in ps:
        r['source'] = 'partscribe'
        r['claude'] = r['claude_cased'].upper()            # case-insensitive reading (VATr++ rows were read in caps)
        im = Image.open(OUT/'crops'/f"{r['id']}.png").convert('L').resize((16*len(r['reference']), 32), Image.Resampling.BICUBIC)
        x = torch.tensor(np.asarray(im, dtype=np.float32)/127.5-1)[None, None]
        with torch.no_grad(): r['ocr'] = decoded(ocr(x), [16*len(r['reference'])], man['alphabet'])[0].upper()
    vat = json.loads((V2/'graded_rows.json').read_text(encoding='utf-8'))
    pair = {}
    for r in vat + ps:
        pair.setdefault((r['part'], r['reference']), {})[r['source']] = r
    for k, d in pair.items():
        d['partscribe']['valid'] = d['step0']['valid']
    ex = lambda rs: sum(r['claude'] == r['reference'] for r in rs)/len(rs)
    cer = lambda rs: sum(ed(r['reference'], r['claude']) for r in rs)/sum(len(r['reference']) for r in rs)
    res = {}
    subsets = {'clean': lambda d: d['step0']['valid'], 'clean_pseudo': lambda d: d['step0']['valid'] and d['step0']['part'] == 'pseudo',
               'clean_real': lambda d: d['step0']['valid'] and d['step0']['part'] == 'real_unseen', 'all': lambda d: True,
               'clean_zero_shot_for_partscribe': lambda d: d['step0']['valid'] and d['partscribe']['zero_shot_for_partscribe'],
               'clean_not_zero_shot': lambda d: d['step0']['valid'] and not d['partscribe']['zero_shot_for_partscribe']}
    for name, f in subsets.items():
        ks = [k for k, d in pair.items() if f(d)]
        if not ks: continue
        res[name] = {'n': len(ks)}
        for src in ('step0', 'step100k', 'partscribe'):
            rs = [pair[k][src] for k in ks]
            s = stats(rs, 'claude'); o = stats(rs, 'ocr')
            res[name][src] = dict(claude_exact=s['exact'], claude_cer=s['cer'], claude_accented=s['accented_char_acc'], claude_groups=s['groups'],
                                  ocr_exact=o['exact'], ocr_cer=o['cer'], ocr_accented=o['accented_char_acc'])
        ps_rs = [pair[k]['partscribe'] for k in ks]
        res[name]['partscribe']['claude_exact_case_sensitive'] = sum(r['claude_cased'] == r['reference'] for r in ps_rs)/len(ps_rs)
        a = {k: pair[k]['step100k'] for k in ks}; b = {k: pair[k]['partscribe'] for k in ks}
        res[name]['partscribe_minus_step100k'] = {'exact': ex(b.values())-ex(a.values()), 'exact_95ci': boot(a, b, ex),
                                                  'cer': cer(b.values())-cer(a.values()), 'cer_95ci': boot(a, b, cer)}
    lower_i = sum('i' in r['claude_cased'] for r in ps)
    res['partscribe_lowercase_i_items'] = lower_i
    (OUT/'scores.json').write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding='utf-8')
    (OUT/'graded_rows.json').write_text(json.dumps(ps, ensure_ascii=False, indent=1), encoding='utf-8')
    # contact sheet: transcript | VATr++ step0 | VATr++ step100k | PartScribe (image + Claude reading each)
    order = sorted(pair, key=lambda k: (not pair[k]['step0']['valid'], k[0] != 'pseudo', k[1]))
    f, fb, fs = ImageFont.truetype(FONT, 20), ImageFont.truetype(FONT, 21), ImageFont.truetype(FONT, 15)
    W_ref, W_img, W_txt, H = 280, 330, 200, 84
    cols = [('Transcript dùng để sinh', W_ref)] + [(n, W_img + W_txt) for n in ('VATr++ bước 0 (trước PNL)', 'VATr++ bước 100k (sau PNL)', 'PartScribe nfd v3 350k')]
    width, per = sum(w for _, w in cols), 25
    (OUT/'contact_sheet').mkdir(exist_ok=True)
    pages = [order[i:i+per] for i in range(0, len(order), per)]
    for p, ks in enumerate(pages, 1):
        sh = Image.new('RGB', (width, 70+H*len(ks)), 'white'); d = ImageDraw.Draw(sh)
        d.text((8, 6), f'Benchmark v2 — trang {p}/{len(pages)} · mỗi mô hình: ảnh sinh + Claude đọc (xanh đúng, đỏ sai; so không phân biệt hoa/thường)', fill='black', font=f)
        x = 0
        for n, w in cols: d.text((x+8, 40), n, fill='black', font=fs); x += w
        for i, k in enumerate(ks):
            y = 70+i*H; dd = pair[k]
            d.line([(0, y), (width, y)], fill=(200, 200, 200)); d.text((8, y+8), k[1], fill='black', font=fb)
            tag = ('âm tiết giả' if k[0] == 'pseudo' else 'từ thật') + f" · writer {dd['step0']['writer']}"
            if dd['partscribe']['zero_shot_for_partscribe']: tag += ' · zero-shot PS'
            d.text((8, y+38), tag, fill=(110, 110, 110), font=fs)
            if not dd['step0']['valid']: d.text((8, y+58), 'KHÔNG HỢP LỆ', fill=(200, 0, 0), font=fs)
            x = W_ref
            for src, base in (('step0', V2), ('step100k', V2), ('partscribe', OUT)):
                r = dd[src]; im = Image.open(base/'crops'/f"{r['id']}.png").convert('L')
                im = im.resize((int(im.width*64/im.height), 64), Image.Resampling.BICUBIC)
                if im.width > W_img-10: im = im.resize((W_img-10, 64), Image.Resampling.BICUBIC)
                sh.paste(im.convert('RGB'), (x+5, y+10)); x += W_img
                shown = r.get('claude_cased', r['claude'])
                d.text((x+6, y+26), shown, fill=(0, 125, 0) if r['claude'] == r['reference'] else (200, 0, 0), font=fb); x += W_txt
        sh.save(OUT/'contact_sheet'/f'contact_{p:02d}.png')
    brief = {n: {s: {m: round(v[m], 3) for m in ('claude_exact', 'claude_cer', 'claude_accented', 'ocr_exact', 'ocr_accented')} for s, v in res[n].items() if s in ('step0', 'step100k', 'partscribe')}
             | {'n': res[n]['n'], 'ps_case_sensitive_exact': round(res[n]['partscribe']['claude_exact_case_sensitive'], 3), 'ps_minus_100k': res[n]['partscribe_minus_step100k']} for n in res if isinstance(res[n], dict)}
    print(json.dumps(brief, ensure_ascii=False, indent=1)); print('lowercase i items', lower_i, 'pages', len(pages))
    print('clean groups', json.dumps({s: res['clean'][s]['claude_groups'] for s in ('step0', 'step100k', 'partscribe')}, ensure_ascii=False))

if __name__ == '__main__':
    main()
