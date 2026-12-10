"""Score the single-style benchmark v2 kit (4 models, one writer), Claude blind + VATr++ frozen OCR; contact sheet."""
import json, sys, unicodedata
from pathlib import Path
import numpy as np, torch
from PIL import Image, ImageDraw, ImageFont
VATR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(VATR))
from scripts.claude_blind_grading_score import stats, boot, ed
from train_vietnamese import CRNN, load_manifest, model_args, decoded
FONT = '/opt/conda/fonts/DejaVuSans.ttf'
SRC = ('step0', 'step100k', 'v2_300k', 'v3_350k')
LABEL = {'step0': 'VATr++ bước 0 (trước PNL)', 'step100k': 'VATr++ 100k (sau PNL)', 'v2_300k': 'PartScribe v2 300k (trước PNL)', 'v3_350k': 'PartScribe v3 350k (sau PNL)'}

def main(out):
    out = Path(out)
    key = {k['id']: k for k in json.loads((out/'KEY_DO_NOT_OPEN_UNTIL_GRADED.json').read_text())}
    for line in (out/'transcripts.tsv').read_text(encoding='utf-8').splitlines():
        i, t = line.split('\t'); key[int(i)]['claude_cased'] = unicodedata.normalize('NFC', t.strip())
    man = load_manifest(Path('/home/giaphk/SpiS-GAN/data/VNOnDB_ViHTGen_HAT2023_PNL_v1.0/manifest.json'))
    ocr = CRNN(model_args(man, 'cpu', False)).eval()
    ocr.load_state_dict(torch.load(VATR/'runs/component176500_pnl_bs8_img50_query50_100000steps/train/benchmark_ocr.pth', map_location='cpu', weights_only=True))
    rows = list(key.values())
    lower = json.loads((out/'run_meta.json').read_text()).get('case') == 'lower'
    for r in rows:
        # accented/group metrics are defined on uppercase glyphs: compare case-insensitively, keep the cased reading
        r['reference_cased'] = r['reference']; r['reference'] = r['reference'].upper()
        r['claude'] = r['claude_cased'].upper()
        im = Image.open(out/'crops'/f"{r['id']}.png").convert('L').resize((16*len(r['reference']), 32), Image.Resampling.BICUBIC)
        with torch.no_grad():
            r['ocr'] = decoded(ocr(torch.tensor(np.asarray(im, dtype=np.float32)/127.5-1)[None, None]), [16*len(r['reference'])], man['alphabet'])[0].upper()
    pair = {}
    for r in rows: pair.setdefault((r['part'], r['reference']), {})[r['source']] = r
    ex = lambda rs: sum(r['claude'] == r['reference'] for r in rs)/len(rs)
    cer = lambda rs: sum(ed(r['reference'], r['claude']) for r in rs)/sum(len(r['reference']) for r in rs)
    res = {}
    for name, f in {'all_clean': lambda k: True, 'pseudo': lambda k: k[0] == 'pseudo', 'real': lambda k: k[0] == 'real_unseen'}.items():
        ks = [k for k in pair if f(k)]; res[name] = {'n': len(ks)}
        for s in SRC:
            rs = [pair[k][s] for k in ks]; c = stats(rs, 'claude'); o = stats(rs, 'ocr')
            res[name][s] = dict(claude_exact_case_sensitive=sum(r['claude_cased'] == r['reference_cased'] for r in rs)/len(rs), claude_exact=c['exact'], claude_cer=c['cer'], claude_accented=c['accented_char_acc'], claude_groups=c['groups'], ocr_exact=o['exact'], ocr_accented=o['accented_char_acc'])
        for a_, b_ in (('step0', 'step100k'), ('v2_300k', 'v3_350k'), ('step100k', 'v2_300k'), ('step100k', 'v3_350k')):
            A = {k: pair[k][a_] for k in ks}; B = {k: pair[k][b_] for k in ks}
            res[name][f'{b_}_minus_{a_}'] = {'exact': ex(B.values())-ex(A.values()), 'exact_95ci': boot(A, B, ex), 'cer': cer(B.values())-cer(A.values()), 'cer_95ci': boot(A, B, cer)}
    (out/'scores.json').write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding='utf-8')
    (out/'graded_rows.json').write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding='utf-8')
    order = sorted(pair, key=lambda k: (k[0] != 'pseudo', k[1]))
    f, fb, fs = ImageFont.truetype(FONT, 20), ImageFont.truetype(FONT, 20), ImageFont.truetype(FONT, 14)
    W_ref, W_img, W_txt, H = 220, 300, 180, 84
    cols = [('Transcript dùng để sinh', W_ref)] + [(LABEL[s], W_img+W_txt) for s in SRC]
    width, per = sum(w for _, w in cols), 22
    (out/'contact_sheet').mkdir(exist_ok=True)
    pages = [order[i:i+per] for i in range(0, len(order), per)]
    w = rows[0].get('writer', '')
    for p, ks in enumerate(pages, 1):
        sh = Image.new('RGB', (width, 70+H*len(ks)), 'white'); d = ImageDraw.Draw(sh)
        d.text((8, 6), f'Benchmark v2 (tập sạch{", chữ thường" if lower else ""}) — style cố định: người viết {json.loads((out/"run_meta.json").read_text())["writer"]} — trang {p}/{len(pages)} · xanh đúng, đỏ sai (Claude đọc)', fill='black', font=f)
        x = 0
        for n, wd in cols: d.text((x+8, 40), n, fill='black', font=fs); x += wd
        for i, k in enumerate(ks):
            y = 70+i*H; dd = pair[k]
            d.line([(0, y), (width, y)], fill=(200, 200, 200)); d.text((8, y+8), dd['step0']['reference_cased'], fill='black', font=fb)
            tag = 'âm tiết giả' if k[0] == 'pseudo' else 'từ thật'
            if dd['v3_350k']['zero_shot_for_partscribe']: tag += ' · zero-shot PS'
            d.text((8, y+38), tag, fill=(110, 110, 110), font=fs)
            x = W_ref
            for s in SRC:
                r = dd[s]; im = Image.open(out/'crops'/f"{r['id']}.png").convert('L')
                im = im.resize((max(1, int(im.width*64/im.height)), 64), Image.Resampling.BICUBIC)
                if im.width > W_img-10: im = im.resize((W_img-10, 64), Image.Resampling.BICUBIC)
                sh.paste(im.convert('RGB'), (x+5, y+10)); x += W_img
                d.text((x+4, y+26), r['claude_cased'], fill=(0, 125, 0) if r['claude'] == r['reference'] else (200, 0, 0), font=fb); x += W_txt
        sh.save(out/'contact_sheet'/f'contact_{p:02d}.png')
    for n in res:
        print(n, res[n]['n'], {s: (round(res[n][s]['claude_exact'], 3), round(res[n][s]['claude_exact_case_sensitive'], 3), round(res[n][s]['claude_cer'], 3), round(res[n][s]['claude_accented'], 3), round(res[n][s]['ocr_exact'], 3)) for s in SRC})
        print('   ', {k: (round(v['exact'], 3), [round(x, 3) for x in v['exact_95ci']]) for k, v in res[n].items() if 'minus' in k})
    print('groups', json.dumps({s: res['all_clean'][s]['claude_groups'] for s in SRC}, ensure_ascii=False))

if __name__ == '__main__':
    main(sys.argv[1])
