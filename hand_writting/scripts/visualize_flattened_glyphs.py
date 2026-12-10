"""Visualize row-major glyph vectors and exhaustive cosine matches, before projection."""
import argparse
import csv
import hashlib
import json
import math
import pickle
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from fontTools.ttLib import TTFont


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def vector_render(chars, size, font_path):
    with TTFont(font_path) as font:
        missing = [c for c in chars if ord(c) not in font.getBestCmap()]
        if missing:
            raise ValueError(f'Missing glyphs: {missing}')
    margin = max(2, size // 16)
    for em in range(size, 0, -1):
        font = ImageFont.truetype(str(font_path), em)
        boxes = [font.getbbox(c, anchor='ls') for c in chars]
        top, bottom = min(b[1] for b in boxes), max(b[3] for b in boxes)
        if bottom - top <= size - 2 * margin and max(b[2] - b[0] for b in boxes) <= size - 2 * margin:
            break
    baseline = (size - (bottom - top)) // 2 - top
    result = []
    for char, box in zip(chars, boxes):
        image = Image.new('L', (size, size), 255)
        x = (size - box[2] + box[0]) // 2 - box[0]
        ImageDraw.Draw(image).text((x, baseline), char, font=font, fill=0, anchor='ls')
        array = 1.0 - np.asarray(image, dtype=np.float64) / 255.0
        if char != ' ':
            assert array.max() > 0, f'Empty glyph: {char}'
        assert not any(np.any(edge) for edge in (array[0], array[-1], array[:, 0], array[:, -1])), char
        result.append(array)
    return np.stack(result), dict(font_size=em, baseline=baseline)


def similarities(bitmaps, threshold):
    flat = bitmaps.reshape(len(bitmaps), -1).astype(np.float64)
    norms = np.linalg.norm(flat, axis=1)
    valid = norms > 0
    normalized = np.divide(flat, norms[:, None], out=np.zeros_like(flat), where=valid[:, None])
    # Stabilize inclusive threshold decisions for exact boundary scores (e.g. 0.8)
    # when nearest-neighbor repetition changes floating-point accumulation order.
    cosine = np.round(np.clip(normalized @ normalized.T, -1, 1), decimals=12)
    cosine[~valid, :] = np.nan
    cosine[:, ~valid] = np.nan
    pairs = [(int(i), int(j), float(cosine[i, j]))
             for i, j in zip(*np.where(np.triu(cosine >= threshold, k=1)))]
    pairs.sort(key=lambda p: (-p[2], p[0], p[1]))
    assert np.allclose(np.diag(cosine)[valid], 1)
    assert np.allclose(cosine, cosine.T, equal_nan=True)
    return flat, cosine, pairs, valid


def label(char):
    return 'SPACE' if char == ' ' else char


def make_sheet(folder, chars, bitmaps, title, threshold, label_font_path):
    n, size, _ = bitmaps.shape
    flat, cosine, pairs, valid = similarities(bitmaps, threshold)
    folder.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(folder / 'vectors_and_cosine.npz',
                        codepoints=np.array([ord(c) for c in chars]),
                        bitmaps=bitmaps.astype(np.float32), flattened=flat.astype(np.float32),
                        cosine=cosine, valid_cosine=valid)
    with (folder / 'similar_pairs.csv').open('w', newline='', encoding='utf-8-sig') as f:
        writer = csv.writer(f)
        writer.writerow(['char_a', 'codepoint_a', 'char_b', 'codepoint_b', 'cosine'])
        for i, j, score in pairs:
            writer.writerow([chars[i], f'U+{ord(chars[i]):04X}', chars[j], f'U+{ord(chars[j]):04X}', f'{score:.10f}'])
    font = ImageFont.truetype(str(label_font_path), 14)
    heading = ImageFont.truetype(str(label_font_path), 22)
    small = ImageFont.truetype(str(label_font_path), 12)
    cols, cw, ch, header = 4, 474, 244, 158
    footer = 60 + math.ceil(min(24, len(pairs)) / 4) * 30
    grid_end = header + math.ceil(n / cols) * ch
    sheet = Image.new('RGB', (cols * cw, grid_end + footer), '#f4f6fa')
    d = ImageDraw.Draw(sheet)
    d.text((18, 12), title, font=heading, fill='#14243b')
    lines = [
        f'{n} training-alphabet characters | {size}x{size} -> {size * size:,} values | cosine >= {threshold:g}: {len(pairs)} unordered pairs',
        'Flatten: C order (row by row), before Linear. Ink=1, background=0; grayscale coverage retained.',
        'Strip reads left to right, top to bottom; wraps every 256 samples for display only. Each sample is preserved.',
        'Card: up to 3 strongest matches + total match count. CSV contains EVERY qualifying pair. Zero vectors: cosine undefined.',
        'Glyph / strip: black=ink (1), white=background (0). Orange border: at least one qualifying match.',
    ]
    for row, line in enumerate(lines):
        d.text((18, 46 + row * 20), line, font=font, fill='#334155')
    for i, char in enumerate(chars):
        x, y = (i % cols) * cw, header + (i // cols) * ch
        matches = [j for j in range(n) if j != i and np.isfinite(cosine[i, j]) and cosine[i, j] >= threshold]
        matches.sort(key=lambda j: (-cosine[i, j], j))
        d.rectangle((x + 5, y + 4, x + cw - 5, y + ch - 5), fill='white',
                    outline='#e79525' if matches else '#cbd5e1', width=2)
        d.text((x + 14, y + 11), f'{label(char)}   U+{ord(char):04X}   |   matches: {len(matches)}', font=font, fill='#14243b')
        glyph = Image.fromarray(np.rint((1 - bitmaps[i]) * 255).astype(np.uint8))
        display_size = max(64, size)
        glyph = glyph.resize((display_size, display_size), Image.Resampling.NEAREST)
        sheet.paste(glyph.convert('RGB'), (x + 14 + (128 - display_size) // 2, y + 40))
        # This is a folded 1-D vector; never a resized/averaged sample sequence.
        strip = Image.fromarray(np.rint((1 - flat[i]) * 255).astype(np.uint8).reshape(-1, 256))
        strip = strip.resize((256, max(16, strip.height)), Image.Resampling.NEAREST)
        sheet.paste(strip.convert('RGB'), (x + 158, y + 43))
        d.text((x + 158, y + 46 + max(16, strip.height)), f'index 0 -> {size * size - 1} | 256 samples/row', font=small, fill='#64748b')
        if not valid[i]:
            d.text((x + 14, y + 174), 'Zero vector: cosine undefined', font=font, fill='#64748b')
        elif not matches:
            d.text((x + 14, y + 174), 'No pair meets threshold', font=font, fill='#64748b')
        for row, j in enumerate(matches[:3]):
            d.text((x + 14, y + 174 + row * 19),
                   f'{label(char)} / {label(chars[j])}  (U+{ord(chars[j]):04X})   cosine={cosine[i, j]:.5f}',
                   font=font, fill='#9a4d08')
    d.text((18, grid_end + 8), 'Highest cosine pairs (full list: similar_pairs.csv)', font=heading, fill='#14243b')
    for k, (i, j, score) in enumerate(pairs[:24]):
        d.text((18 + (k % 4) * cw, grid_end + 44 + (k // 4) * 30),
               f'{label(chars[i])} / {label(chars[j])}   {score:.5f}', font=font, fill='#9a4d08')
    sheet.save(folder / 'contact_sheet.png')
    preview = sheet.copy()
    preview.thumbnail((948, 6500))
    preview.save(folder / 'overview.png')
    return dict(size=size, vector_length=size * size, characters=n, qualifying_pairs=len(pairs),
                zero_vectors=[f'U+{ord(chars[i]):04X}' for i in range(n) if not valid[i]],
                top_pairs=[dict(a=chars[i], b=chars[j], cosine=s) for i, j, s in pairs[:10]])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--glyphs', type=Path, required=True)
    parser.add_argument('--font', type=Path, default=Path('/opt/conda/fonts/DejaVuSans.ttf'))
    parser.add_argument('--output', type=Path, default=Path('artifacts/flattened_glyphs'))
    parser.add_argument('--threshold', type=float, default=.8)
    args = parser.parse_args()
    if not -1 <= args.threshold <= 1:
        parser.error('threshold must be between -1 and 1')
    args.output.mkdir(parents=True, exist_ok=True)
    manifest = json.loads(args.manifest.read_text())
    chars = list(manifest['alphabet'])
    assert len(chars) == len(set(chars))
    # Only load the trusted local training artifact supplied by the caller.
    symbols = pickle.loads(args.glyphs.read_bytes())
    lookup = {symbol['idx'][0]: np.asarray(symbol['mat'], dtype=np.float64) for symbol in symbols}
    original = np.stack([lookup[ord(c)] for c in chars])
    assert original.shape == (len(chars), 16, 16)
    assert np.isin(original, [0, 1]).all()
    assert digest(args.glyphs) == manifest['glyph_sha256']
    # Preserve exact source inputs for regeneration without the external directory.
    (args.output / 'source_unifont.pickle').write_bytes(args.glyphs.read_bytes())
    (args.output / 'source_manifest.json').write_bytes(args.manifest.read_bytes())
    metadata = dict(alphabet=''.join(chars), threshold=args.threshold,
                    glyph_sha256=digest(args.glyphs), font=str(args.font), font_sha256=digest(args.font),
                    flatten_order='C', cosine_input='flattened ink coverage, before Linear',
                    cosine_rounding_decimals=12, results={})
    baseline_cosine = None
    for size in (16, 32, 64, 128):
        scale = size // 16
        bitmaps = np.repeat(np.repeat(original, scale, axis=1), scale, axis=2)
        current_cosine = similarities(bitmaps, args.threshold)[1]
        if baseline_cosine is None:
            baseline_cosine = current_cosine
        else:
            assert np.allclose(current_cosine, baseline_cosine, equal_nan=True, atol=1e-12)
        key = f'unifont_{size}x{size}'
        source = 'native bitmap' if size == 16 else f'nearest-neighbor x{scale} from 16x16; no new detail'
        metadata['results'][key] = make_sheet(args.output / key, chars, bitmaps,
                                              f'UniFont {size}x{size} | {source}', args.threshold, args.font)
        print(key, metadata['results'][key]['qualifying_pairs'], flush=True)
        key = f'dejavu_direct_{size}x{size}'
        vector, rendering = vector_render(chars, size, args.font)
        metadata['results'][key] = make_sheet(args.output / key, chars, vector,
                                              f'DejaVu Sans {size}x{size} | direct vector rasterization', args.threshold, args.font)
        metadata['results'][key].update(rendering)
        print(key, metadata['results'][key]['qualifying_pairs'], flush=True)
    (args.output / 'metadata.json').write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + '\n')
    readme = '''# Flattened glyph contact sheets

All 207 characters in the source training manifest, including SPACE. No padding token.
Each card displays the glyph, its C-order flattened values (display wraps at 256
samples, with no averaging), up to three strongest cosine matches >= 0.8, and
the total number of matching characters. Each resolution has an exhaustive
`similar_pairs.csv` (unique unordered pairs, descending cosine) and
`vectors_and_cosine.npz` (bitmaps, flattened vectors, codepoints, cosine matrix,
valid-cosine mask). SPACE has a zero vector: cosine is NaN and pairs are excluded.
PNG strips show ink as black for readability; numerical ink=1, background=0.
Cosine uses original float64 flattened ink coverage BEFORE learned projection.
Scores are rounded to 12 decimals before the inclusive threshold comparison,
to stabilize floating-point accumulation at the exact 0.8 boundary.
The source UniFont boolean values are preserved; DejaVu grayscale coverage is
`1 - uint8 / 255`, with no thresholding, shifting, cropping or per-glyph alignment.

## Sources and interpretation

`unifont_16x16` is the original manifest-verified training bitmap. Higher UniFont
sizes repeat original pixels with nearest neighbor: they add no detail, and
their cosine matrices are verified equal to the native 16x16 matrix.

`dejavu_direct_*` is a supplementary controlled resolution series: DejaVu Sans
rendered directly at 16/32/64/128 with FreeType, using one baseline and font size
per resolution. These are NOT UniFont or the model's current input. Do not
attribute a difference between UniFont and DejaVu solely to resolution.
The existing 228-character visualizations are not the training alphabet; this
report uses all and only the 207 characters of the training manifest.

Native-size samples are preserved in NPZ. Small glyph previews are enlarged
with nearest neighbor for visibility. `contact_sheet.png` is the full-resolution
sheet; `overview.png` is a reduced navigation preview. Scores are not predictions
of generation errors. Source hashes, full alphabet, counts and rendering
parameters are in `metadata.json`.

## Regenerate from repository root

```sh
/opt/conda/bin/python scripts/visualize_flattened_glyphs.py \\
  --manifest artifacts/flattened_glyphs/source_manifest.json \\
  --glyphs artifacts/flattened_glyphs/source_unifont.pickle
```
'''
    (args.output / 'README.md').write_text(readme)
    links = ['<meta charset="utf-8"><title>Flattened glyph contact sheets</title>',
             '<h1>Flattened glyph contact sheets</h1>',
             '<p>207 training characters; cosine ≥ 0.8, before Linear; zero vectors excluded.</p>',
             '<p>UniFont 32/64/128: nearest-neighbor enlargement of the original 16×16 bitmap. '
             'DejaVu: supplementary direct rasterization series, a different font.</p>',
             '<table border="1" cellpadding="10"><tr><th>Source</th><th>Sheet</th><th>Pairs ≥ 0.8</th><th>All pairs</th></tr>']
    for key, result in metadata['results'].items():
        links.append(f'<tr><td>{key}</td><td><a href="{key}/contact_sheet.png">Open full sheet</a></td>'
                     f'<td>{result["qualifying_pairs"]}</td><td><a href="{key}/similar_pairs.csv">CSV</a></td></tr>')
    links.append('</table>')
    (args.output / 'index.html').write_text('\n'.join(links))


if __name__ == '__main__':
    main()
