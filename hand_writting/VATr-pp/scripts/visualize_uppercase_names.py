"""Visualize generation of uppercase Vietnamese proper names covering every uppercase accented glyph.

Styles come from FixedBenchmark (seed 20261111, val split) so panels match the training benchmark.
OCR is the frozen benchmark/supervisor OCR: a proxy, not an independent quality metric.
"""
import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import torch
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from data.vietnamese import load_manifest  # noqa: E402
from models.model import Generator  # noqa: E402
from models.OCR_network import CRNN, strLabelConverter  # noqa: E402
from train_vietnamese import decoded, model_args, unaccent  # noqa: E402
from util.vietnamese_benchmark import FixedBenchmark  # noqa: E402

# (group, phrase). Proper names first; common words only for glyphs without a natural name.
# Cases, font and alignment live in util/vietnamese_uppercase.py (shared with the training benchmark).
from util.vietnamese_uppercase import CASES, FONT, align_errors, is_upper_accented  # noqa: E402


def main():
    root = Path(__file__).resolve().parents[1]
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint', type=Path, default=root/'runs/weights_upload_261114/component_176500_generator.pth')
    p.add_argument('--ocr', type=Path, default=root/'runs/weights_upload_261114/benchmark_ocr.pth')
    p.add_argument('--output', type=Path, default=root/'runs/uppercase_names_vis_261117')
    p.add_argument('--rows-per-page', type=int, default=13)
    p.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    checkpoint = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
    manifest = load_manifest(Path(checkpoint['config']['manifest']))
    alphabet = manifest['alphabet']
    if alphabet != checkpoint['alphabet']:
        raise ValueError('Checkpoint and manifest alphabets differ')
    words = sorted({w for _, phrase in CASES for w in phrase.split()})
    if set(''.join(words)) - set(alphabet):
        raise ValueError(f'Unsupported characters: {set("".join(words))-set(alphabet)}')
    targets = [c for c in alphabet if is_upper_accented(c)]
    covered = Counter(c for _, phrase in CASES for c in phrase if is_upper_accented(c))
    missing = [c for c in targets if not covered[c]]
    if missing:
        raise ValueError(f'Uncovered uppercase glyphs: {missing}')

    cfg = model_args(manifest, args.device, not checkpoint['config']['legacy_generator_layout'])
    cfg.correct_style_layout = not checkpoint['config']['legacy_generator_layout']
    generator = Generator(cfg).to(args.device).eval()
    generator.load_state_dict(checkpoint['model']['G'], strict=True)
    ocr = CRNN(cfg).to(args.device).eval()
    ocr.load_state_dict(torch.load(args.ocr, map_location='cpu', weights_only=False), strict=True)
    converter = strLabelConverter(alphabet)
    n = checkpoint['config']['num_examples']

    small = FixedBenchmark(manifest, n, args.output/'styles_panel', args.device)
    full = FixedBenchmark(manifest, n, args.output/'styles_all_val', args.device, expanded=True)

    @torch.no_grad()
    def generate_all(bench):
        out = {}
        for writer, style in zip(bench.writers, bench.styles):
            memory = generator.compute_style(style)
            for word in words:
                query, _, _ = converter.encode([word])
                fake = generator.generate(memory, query.to(args.device))
                pred = decoded(ocr(fake), [16*len(word)], alphabet)[0]
                img = Image.fromarray(((fake[0, 0].clamp(-1, 1).cpu().numpy()+1)*127.5).astype('uint8'))
                out[writer, word] = (img, pred)
        return out

    panel_results = generate_all(small)
    all_results = generate_all(full)

    # Panels: rows = phrases, columns = 4 benchmark writers.
    font = ImageFont.truetype(FONT, 16)
    bold = ImageFont.truetype(FONT, 18)
    label_w, cell_w, cell_h, scale = 300, 560, 104, 2
    pages = [CASES[i:i+args.rows_per_page] for i in range(0, len(CASES), args.rows_per_page)]
    for page_no, page in enumerate(pages, 1):
        panel = Image.new('RGB', (label_w+cell_w*len(small.writers), 34+cell_h*len(page)), 'white')
        draw = ImageDraw.Draw(panel)
        for c, writer in enumerate(small.writers):
            draw.text((label_w+c*cell_w+6, 8), f'writer {writer}', fill='black', font=bold)
        for r, (group, phrase) in enumerate(page):
            y = 34+r*cell_h
            draw.line([(0, y), (panel.width, y)], fill=(200, 200, 200))
            draw.text((6, y+10), phrase, fill='black', font=bold)
            rare = ''.join(dict.fromkeys(c for c in phrase if is_upper_accented(c)))
            draw.text((6, y+38), f'[{group}] {rare}', fill=(90, 90, 90), font=font)
            for c, writer in enumerate(small.writers):
                imgs = [panel_results[writer, w][0] for w in phrase.split()]
                preds = [panel_results[writer, w][1] for w in phrase.split()]
                strip = Image.new('L', (sum(i.width for i in imgs)+12*(len(imgs)-1), 32), 255)
                x = 0
                for i in imgs:
                    strip.paste(i, (x, 0)); x += i.width+12
                strip = strip.resize((strip.width*scale, 32*scale), Image.Resampling.NEAREST)
                if strip.width > cell_w-12:
                    strip = strip.resize((cell_w-12, 32*scale), Image.Resampling.BILINEAR)
                x0 = label_w+c*cell_w+6
                panel.paste(strip.convert('RGB'), (x0, y+6))
                ok = ' '.join(preds) == phrase
                draw.text((x0, y+6+32*scale+4), 'OCR: '+' '.join(preds), fill=(0, 120, 0) if ok else (200, 0, 0), font=font)
        panel.save(args.output/f'panel_{page_no:02d}.png')

    # Statistics over all 30 development writers (proxy OCR).
    per_char = defaultdict(lambda: Counter())
    confusions = defaultdict(Counter)
    per_word = {}
    for word in words:
        exact = 0
        for writer in full.writers:
            pred = all_results[writer, word][1]
            exact += pred == word
            for ref_c, ok, hyp_c in align_errors(word, pred):
                per_char[ref_c]['n'] += 1
                per_char[ref_c]['err'] += not ok
                per_char[ref_c]['base_err'] += unaccent(ref_c) != unaccent(hyp_c)
                if not ok:
                    confusions[ref_c][hyp_c or '∅'] += 1
        per_word[word] = exact/len(full.writers)
    train_freq = Counter()
    from data.vietnamese import PackedH5
    train = PackedH5(manifest, split='train')
    for label in train.labels:
        train_freq.update(label)
    rows = []
    for c in targets:
        s = per_char[c]
        rows.append(dict(char=c, train_count=train_freq[c], samples=s['n'], error_rate=s['err']/s['n'],
                         base_letter_error_rate=s['base_err']/s['n'],
                         top_confusions=confusions[c].most_common(3)))
    rows.sort(key=lambda r: -r['error_rate'])
    summary = dict(checkpoint=str(args.checkpoint), checkpoint_step=checkpoint['step'], ocr=str(args.ocr),
                   evaluator='frozen benchmark OCR (supervisor proxy), not independent',
                   panel_writers=small.writers, stats_writers=len(full.writers), cases=CASES,
                   word_exact_rate=dict(sorted(per_word.items(), key=lambda kv: kv[1])), per_char=rows)
    (args.output/'summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')

    # Char-level chart: error rate per uppercase accented glyph, sorted by train frequency.
    chart_rows = sorted(rows, key=lambda r: r['train_count'])
    cw, ch, top = 34, 260, 30
    chart = Image.new('RGB', (60+cw*len(chart_rows), top+ch+80), 'white')
    draw = ImageDraw.Draw(chart)
    draw.text((6, 4), 'Tỷ lệ lỗi OCR proxy theo ký tự (30 writer val); trục x sắp theo tần suất train tăng dần', fill='black', font=font)
    for k in range(0, 101, 25):
        yy = top+ch-ch*k/100
        draw.line([(50, yy), (chart.width, yy)], fill=(225, 225, 225))
        draw.text((6, yy-8), f'{k}%', fill=(90, 90, 90), font=font)
    for i, r in enumerate(chart_rows):
        x = 60+i*cw
        h = ch*r['error_rate']
        draw.rectangle([x+4, top+ch-h, x+cw-4, top+ch], fill=(214, 96, 77))
        draw.text((x+8, top+ch+6), r['char'], fill='black', font=bold)
        draw.text((x+2, top+ch+34), str(r['train_count']), fill=(90, 90, 90), font=ImageFont.truetype(
            FONT, 11))
    chart.save(args.output/'char_error_chart.png')

    print(json.dumps(dict(pages=len(pages), words=len(words), glyphs=len(targets),
                          worst=[(r['char'], round(r['error_rate'], 2), r['train_count']) for r in rows[:15]]),
                     ensure_ascii=False))


if __name__ == '__main__':
    main()
