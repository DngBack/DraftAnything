"""Benchmark v2: validity filter, clean-subset rescoring and a contact sheet
(generation transcript | step0 image + Claude reading | step100k image + Claude reading)."""
import json, re, sys, unicodedata
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from scripts.claude_blind_grading_score import stats, boot, ed

TONES = {'̀', '́', '̃', '̉', '̣'}
FONT = '/opt/conda/fonts/DejaVuSans.ttf'
# Vietnamese syllable: onset? + vowel nucleus + coda?
SYL = re.compile(r'^(NGH|NG|NH|PH|TH|TR|CH|KH|GH|GI|QU|[BCDĐGHKLMNPRSTVX])?([AĂÂEÊIOÔƠUƯY]{1,3})(NG|NH|CH|[CMNPTIUOY])?$')

def valid(word):
    d = unicodedata.normalize('NFD', word)
    if sum(c in TONES for c in d) > 1 or len(word) > 7:
        return False
    base = unicodedata.normalize('NFC', ''.join(c for c in d if c not in TONES))
    return bool(SYL.match(base))

def main(out):
    out = Path(out)
    rows = json.loads((out/'graded_rows.json').read_text(encoding='utf-8'))
    for r in rows:
        r['valid'] = valid(r['reference'])
    # clean-subset rescoring
    res = {}
    ex = lambda rs: sum(r['claude'] == r['reference'] for r in rs)/len(rs)
    cer = lambda rs: sum(ed(r['reference'], r['claude']) for r in rs)/sum(len(r['reference']) for r in rs)
    for part in ('all', 'real_unseen', 'pseudo'):
        sel = lambda r: r['valid'] and (part == 'all' or r['part'] == part)
        res[part] = {s: {'claude': stats([r for r in rows if r['source'] == s and sel(r)], 'claude'),
                         'ocr_proxy': stats([r for r in rows if r['source'] == s and sel(r)], 'ocr')} for s in ('step0', 'step100k')}
        a = {(r['part'], r['reference']): r for r in rows if r['source'] == 'step0' and sel(r)}
        b = {(r['part'], r['reference']): r for r in rows if r['source'] == 'step100k' and sel(r)}
        res[part]['delta_claude'] = {'n_pairs': len(a), 'exact': ex(b.values())-ex(a.values()), 'exact_95ci': boot(a, b, ex),
                                     'cer': cer(b.values())-cer(a.values()), 'cer_95ci': boot(a, b, cer)}
    (out/'scores_clean.json').write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding='utf-8')
    (out/'graded_rows.json').write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding='utf-8')
    # contact sheet
    pairs = {}
    for r in rows:
        pairs.setdefault((r['part'], r['reference']), {})[r['source']] = r
    order = sorted(pairs, key=lambda k: (k[0] != 'pseudo', not pairs[k]['step0']['valid'], k[1]))
    f, fb, fs = ImageFont.truetype(FONT, 20), ImageFont.truetype(FONT, 22), ImageFont.truetype(FONT, 15)
    W_ref, W_img, W_txt, H, scale = 300, 400, 230, 84, 2
    cols = [('Transcript dùng để sinh', W_ref), ('Ảnh sinh — bước 0 (trước PNL)', W_img), ('Claude đọc', W_txt),
            ('Ảnh sinh — bước 100k (sau PNL)', W_img), ('Claude đọc', W_txt)]
    width, per_page = sum(w for _, w in cols), 25
    (out/'contact_sheet').mkdir(exist_ok=True)
    green, red, grey = (0, 125, 0), (200, 0, 0), (110, 110, 110)
    pages = [order[i:i+per_page] for i in range(0, len(order), per_page)]
    for p, keys in enumerate(pages, 1):
        sheet = Image.new('RGB', (width, 70 + H*len(keys)), 'white'); d = ImageDraw.Draw(sheet)
        d.text((8, 6), f'Benchmark v2 — trang {p}/{len(pages)} · xanh = Claude đọc đúng, đỏ = sai · writer ghi dưới transcript', fill='black', font=f)
        x = 0
        for name, w in cols:
            d.text((x+8, 38), name, fill='black', font=fs); x += w
        for i, k in enumerate(keys):
            y = 70 + i*H; r0, r1 = pairs[k]['step0'], pairs[k]['step100k']
            d.line([(0, y), (width, y)], fill=(200, 200, 200))
            d.text((8, y+8), k[1], fill='black', font=fb)
            tag = ('âm tiết giả' if k[0] == 'pseudo' else 'từ thật chưa thấy') + f' · writer {r0["writer"]}'
            if k[0] == 'pseudo': tag += f' · đích {r0["target"]}'
            d.text((8, y+40), tag, fill=grey, font=fs)
            if not r0['valid']:
                d.text((8, y+60), 'KHÔNG HỢP LỆ — loại khỏi tập sạch', fill=red, font=fs)
            x = W_ref
            for r in (r0, r1):
                im = Image.open(out/'crops'/f"{r['id']}.png").convert('L')
                im = im.resize((im.width*scale, 32*scale), Image.Resampling.BICUBIC)
                if im.width > W_img-12: im = im.resize((W_img-12, 32*scale), Image.Resampling.BICUBIC)
                sheet.paste(im.convert('RGB'), (x+6, y+10)); x += W_img
                d.text((x+8, y+24), r['claude'], fill=green if r['claude'] == r['reference'] else red, font=fb); x += W_txt
        sheet.save(out/'contact_sheet'/f'contact_{p:02d}.png')
    n_valid = sum(1 for k in pairs if pairs[k]['step0']['valid'])
    print(f'items={len(pairs)} valid={n_valid} (pseudo {sum(1 for k in pairs if k[0]=="pseudo" and pairs[k]["step0"]["valid"])}/67, real {sum(1 for k in pairs if k[0]=="real_unseen" and pairs[k]["step0"]["valid"])}/118) pages={len(pages)}')
    brief = {p: {s: {m: (round(v['claude'][m], 3), round(v['ocr_proxy'][m], 3)) for m in ('exact', 'cer', 'accented_char_acc')} | {'groups_claude': v['claude']['groups']} for s, v in res[p].items() if s.startswith('step')} | {'delta': res[p]['delta_claude']} for p in res}
    print(json.dumps(brief, ensure_ascii=False, indent=1))

if __name__ == '__main__':
    main(sys.argv[1])
