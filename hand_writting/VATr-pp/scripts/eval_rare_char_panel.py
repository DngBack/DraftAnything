"""Rare/absent character panel from docs/261118_report_Do_phu_ky_tu_tieng_Viet_tap_huan_luyen.md.

Panel = the 64 characters the report lists as absent (43), very rare (11) or observed-wrong (10), plus 5
controls the report says are generated correctly. Per character: the character alone and the report's
example words. Every item is generated for several validation writers with the checkpoint, read by the fixed
warmup OCR (benchmark_ocr.pth) and scored. The OCR is also the content supervisor, so it is a proxy.

    python scripts/eval_rare_char_panel.py --checkpoint runs/<run>/train/checkpoint_100000.pth
"""
import argparse, json, re, sys, types, unicodedata as ud
from collections import defaultdict
from pathlib import Path

try:
    import cv2  # noqa: F401  (only needed by training augmentations)
except ImportError:
    _c = types.ModuleType('cv2'); _c.__file__ = '/nonexistent/cv2.py'; _c.__getattr__ = lambda n: 0; sys.modules['cv2'] = _c

import torch
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from data.vietnamese import PackedH5, load_manifest  # noqa: E402
from models.OCR_network import CRNN, strLabelConverter  # noqa: E402
from models.model import Generator  # noqa: E402
from train_vietnamese import decoded, edit_distance, model_args, seed_all, unaccent  # noqa: E402

REPORT = ROOT / 'docs/261118_report_Do_phu_ky_tu_tieng_Viet_tap_huan_luyen.md'
GROUPS = {'Vắng mặt': 'absent', 'Rất ít mẫu': 'very_rare', 'Có ảnh huấn luyện, mẫu sinh sai theo quan sát': 'observed_wrong'}
CONTROL = {'Ả': ['ẢNH', 'ẢO'], 'Á': ['ÁO', 'CÁC'], 'Â': ['ÂM', 'NHÂN'], 'Ú': ['NÚI', 'MÚA'], 'À': ['VÀ', 'CÀ']}
FONT = '/opt/conda/fonts/DejaVuSans.ttf'


def build_panel():
    group, panel = None, []
    for line in REPORT.read_text(encoding='utf-8').splitlines():
        m = re.match(r'#+ (.+)', line)
        if m:                      # any heading resets the group; only the three listed sub-sections count
            group = GROUPS.get(m.group(1).strip())
            continue
        if group and line.startswith('| `'):
            cols = [c.strip() for c in line.strip('|').split('|')]
            ch = ud.normalize('NFC', cols[0].strip('`'))
            words = [ud.normalize('NFC', w) for w in re.findall(r'`([^`]+)`', cols[5])]
            panel.append(dict(char=ch, group=group, stand_alone=ch, words=words))
    for ch, words in CONTROL.items():
        panel.append(dict(char=ch, group='control', stand_alone=ch, words=words))
    return panel


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--checkpoint', type=Path, required=True)
    ap.add_argument('--ocr', type=Path, help='default: benchmark_ocr.pth next to the checkpoint')
    ap.add_argument('--writers', type=int, nargs='+', default=[35, 43, 58, 67, 89, 105])
    ap.add_argument('--seed', type=int, default=742)
    ap.add_argument('--out', type=Path, required=True)
    a = ap.parse_args()
    dev = 'cuda'
    seed_all(a.seed)
    ck = torch.load(a.checkpoint, map_location='cpu', weights_only=False)
    man = load_manifest(Path(ck['config']['manifest']), verify_sources=False)
    assert ck['alphabet'] == man['alphabet']
    cfg = model_args(man, dev, not ck['config']['legacy_generator_layout'])
    cfg.correct_style_layout = not ck['config']['legacy_generator_layout']
    gen = Generator(cfg).to(dev).eval(); gen.load_state_dict(ck['model']['G'], strict=True)
    ocr = CRNN(cfg).to(dev).eval()
    ocr.load_state_dict(torch.load(a.ocr or a.checkpoint.parent / 'benchmark_ocr.pth', map_location='cpu', weights_only=True))
    conv = strLabelConverter(ck['alphabet'])
    panel = build_panel()
    items = []
    for p in panel:
        items.append(dict(char=p['char'], group=p['group'], kind='standalone', text=p['stand_alone']))
        items += [dict(char=p['char'], group=p['group'], kind='word', text=w) for w in p['words']]
    for it in items:
        conv.encode([it['text']])           # fails early on an out-of-alphabet text
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / 'panel.json').write_text(json.dumps(panel, ensure_ascii=False, indent=1))
    ds = PackedH5(man, 'val', style=True, num_examples=ck['config']['num_examples'])
    recs, imgs = [], {}
    with torch.inference_mode():
        for w in a.writers:
            mem = gen.compute_style(ds[ds.indices.index(ds.pools[w][0])]['style'][None].to(dev))
            for k, it in enumerate(items):
                q, _, _ = conv.encode([it['text']])
                fake = gen.generate(mem, q.to(dev))
                pred = decoded(ocr(fake), [16 * len(it['text'])], ck['alphabet'])[0]
                imgs[(w, k)] = Image.fromarray(((fake[0, 0].clamp(-1, 1).cpu().numpy() + 1) * 127.5).astype('uint8'))
                t = it['text']
                recs.append(dict(it, writer=w, idx=k, pred=pred, exact=pred == t, edits=edit_distance(t, pred),
                                 edits_plain=edit_distance(unaccent(t), unaccent(pred)),
                                 char_hit=it['char'] in pred))
    # ---- scores
    def agg(rs):
        n = len(rs); L = sum(len(r['text']) for r in rs)
        return dict(n=n, exact=sum(r['exact'] for r in rs) / n, cer=sum(r['edits'] for r in rs) / L,
                    cer_no_diacritics=sum(r['edits_plain'] for r in rs) / sum(len(unaccent(r['text'])) for r in rs),
                    char_hit=sum(r['char_hit'] for r in rs) / n)
    res = dict(checkpoint=str(a.checkpoint), step=ck['step'], writers=a.writers, ocr='benchmark_ocr.pth (supervisor proxy)',
               overall={}, by_group={}, by_kind={}, by_char={})
    res['overall'] = agg(recs)
    for g in ['absent', 'very_rare', 'observed_wrong', 'control']:
        res['by_group'][g] = agg([r for r in recs if r['group'] == g])
        for kind in ('standalone', 'word'):
            res['by_kind'][f'{g}/{kind}'] = agg([r for r in recs if r['group'] == g and r['kind'] == kind])
    for p in panel:
        rs = [r for r in recs if r['char'] == p['char']]
        res['by_char'][p['char']] = dict(group=p['group'], **agg(rs),
                                         standalone_exact=agg([r for r in rs if r['kind'] == 'standalone'])['exact'],
                                         word_exact=agg([r for r in rs if r['kind'] == 'word'])['exact'])
    (a.out / 'results.json').write_text(json.dumps(res, ensure_ascii=False, indent=1))
    (a.out / 'records.jsonl').write_text('\n'.join(json.dumps(r, ensure_ascii=False) for r in recs) + '\n')
    # ---- sheets: one row per character, columns = items, cell = writer images + OCR prediction
    font = ImageFont.truetype(FONT, 13); big = ImageFont.truetype(FONT, 17)
    show = a.writers[:3]
    per_char = defaultdict(list)
    for k, it in enumerate(items):
        per_char[it['char']].append(k)
    chars = [p['char'] for p in panel]
    rows_per_page = 12
    cellw, rowh = 230, 3 * 52 + 10
    for pg in range(0, len(chars), rows_per_page):
        sub = chars[pg:pg + rows_per_page]
        sheet = Image.new('RGB', (70 + 3 * cellw, 30 + len(sub) * rowh), 'white'); d = ImageDraw.Draw(sheet)
        for j, h in enumerate(['đứng riêng', 'từ 1', 'từ 2']):
            d.text((70 + j * cellw, 6), h, fill='black', font=font)
        for r, ch in enumerate(sub):
            y = 30 + r * rowh
            d.text((6, y + 8), ch, fill='black', font=big)
            d.text((6, y + 34), next(p['group'] for p in panel if p['char'] == ch)[:8], fill='gray', font=font)
            for j, k in enumerate(per_char[ch]):
                for wi, w in enumerate(show):
                    im = imgs[(w, k)]; im = im.resize((min(im.width * 3 // 2, cellw - 10), 48))
                    x, yy = 70 + j * cellw, y + wi * 52
                    sheet.paste(im.convert('RGB'), (x, yy))
                    rec = next(q for q in recs if q['writer'] == w and q['idx'] == k)
                    d.text((x + im.width + 4, yy + 16), f"{rec['pred']}", fill=(0, 140, 0) if rec['exact'] else (200, 0, 0), font=font)
                d.text((x, y + 3 * 52 - 4), items[k]['text'], fill='black', font=font) if False else None
            d.line([(0, y + rowh - 4), (sheet.width, y + rowh - 4)], fill=(210, 210, 210))
        sheet.save(a.out / f'sheet_{pg // rows_per_page + 1:02d}.png')
    print(json.dumps(res['overall']), json.dumps(res['by_group'], ensure_ascii=False), sep='\n')


if __name__ == '__main__':
    main()
