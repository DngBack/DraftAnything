"""Render contact sheets from the trusted local Vietnamese Unifont subset."""
import argparse
import hashlib
import json
import pickle
import unicodedata
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parents[1]
FONT = '/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf'
TONES = ('', '\u0300', '\u0301', '\u0309', '\u0303', '\u0323')


def render(glyphs, rows, title, subtitle, path, headers=None):
    cell_w, cell_h, margin, top = 144, 182, 28, 110
    cols = max(map(len, rows))
    if headers:
        top += 36
    canvas = Image.new('RGB', (margin * 2 + cols * cell_w,
                               top + len(rows) * cell_h + margin), '#f1f5f9')
    draw = ImageDraw.Draw(canvas)
    title_font = ImageFont.truetype(FONT, 28)
    label_font = ImageFont.truetype(FONT, 22)
    small_font = ImageFont.truetype(FONT, 15)
    draw.text((margin, 18), title, font=title_font, fill='#0f172a')
    draw.text((margin, 61), subtitle, font=small_font, fill='#475569')
    if headers:
        for col, label in enumerate(headers):
            draw.text((margin + (col + .5) * cell_w, 116), label,
                      font=label_font, fill='#334155', anchor='mm')
    for r, row in enumerate(rows):
        for c, char in enumerate(row):
            x, y = margin + c * cell_w, top + r * cell_h
            draw.rounded_rectangle((x + 3, y + 3, x + cell_w - 3, y + cell_h - 3),
                                   radius=8, fill='white', outline='#cbd5e1')
            mat = np.asarray(glyphs[char])
            if mat.shape != (16, 16):
                raise ValueError(f'Unexpected glyph shape for {char!r}: {mat.shape}')
            # Preserve every source pixel: True means ink, with no interpolation.
            tile = Image.fromarray(np.where(mat, 0, 255).astype('uint8'))
            tile = tile.resize((96, 96), Image.Resampling.NEAREST).convert('RGB')
            canvas.paste(tile, (x + 24, y + 12))
            draw.rectangle((x + 23, y + 11, x + 120, y + 108), outline='#e2e8f0')
            draw.text((x + cell_w / 2, y + 128), 'SPACE' if char == ' ' else char,
                      font=label_font, fill='#0f172a', anchor='mm')
            draw.text((x + cell_w / 2, y + 158), f'U+{ord(char):04X}',
                      font=small_font, fill='#64748b', anchor='mm')
    canvas.save(path)
    return {'file': path.name, 'size': list(canvas.size),
            'characters': ''.join(''.join(row) for row in rows)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--glyphs', type=Path, default=ROOT / 'files/vietnamese/unifont.pickle')
    parser.add_argument('--charset', type=Path, default=ROOT / 'files/vietnamese/charset.json')
    parser.add_argument('--output', type=Path, default=ROOT / 'outputs/unifont_contact_sheets')
    args = parser.parse_args()
    alphabet = json.loads(args.charset.read_text(encoding='utf-8'))['alphabet']
    glyphs = {chr(s['idx'][0]): s['mat'] for s in pickle.loads(args.glyphs.read_bytes())}
    missing = set(alphabet) - glyphs.keys()
    if missing:
        raise ValueError(f'Missing glyphs: {sorted(missing)}')
    args.output.mkdir(parents=True, exist_ok=True)
    sheets = []

    def save(rows, title, name, headers=None):
        count = sum(map(len, rows))
        sheets.append(render(glyphs, rows, title,
                             f'{count} glyphs | Source: 16 x 16 | Display: 6x nearest-neighbor | Black = ink',
                             args.output / name, headers))

    save([alphabet[i:i + 12] for i in range(0, len(alphabet), 12)],
         'Unifont - complete Vietnamese model charset', '01_all_207.png')
    for uppercase, name in ((False, '02_vowels_lowercase.png'), (True, '03_vowels_uppercase.png')):
        bases = 'aăâeêioôơuưy'
        if uppercase:
            bases = bases.upper()
        rows = [[unicodedata.normalize('NFC', base + tone) for tone in TONES] for base in bases]
        save(rows, f'Vietnamese vowels - {"uppercase" if uppercase else "lowercase"}', name,
             ['Ngang', 'Huyền', 'Sắc', 'Hỏi', 'Ngã', 'Nặng'])
    others = ''.join(c for c in alphabet if ord(c) < 128 or c in 'Đđ')
    save([others[i:i + 10] for i in range(0, len(others), 10)],
         'Unifont - Latin letters, digits, punctuation and Đ/đ', '04_latin_digits_symbols.png')
    metadata = {'glyph_sha256': hashlib.sha256(args.glyphs.read_bytes()).hexdigest(),
                'charset_count': len(alphabet), 'sheets': sheets}
    (args.output / 'index.json').write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(metadata, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
