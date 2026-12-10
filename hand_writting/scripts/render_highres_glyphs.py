"""Render vector outlines directly into three glyph resolutions and contact sheets."""
import argparse
import json
import math
from pathlib import Path
import unicodedata

import numpy as np
from fontTools.ttLib import TTFont
from PIL import Image, ImageDraw, ImageFont


def characters():
    chars = list(map(chr, range(33, 127)))
    chars += list('ĂăÂâĐđÊêÔôƠơƯư')
    for base in 'AĂÂEÊIOÔƠUƯY':
        for letter in (base, base.lower()):
            for tone in ('\u0300', '\u0301', '\u0309', '\u0303', '\u0323'):
                chars.append(unicodedata.normalize('NFC', letter + tone))
    return list(dict.fromkeys(chars))


def render(font_path, output):
    chars = characters()
    with TTFont(font_path) as font:
        cmap = font.getBestCmap()
        missing = [c for c in chars if ord(c) not in cmap]
        if missing:
            raise ValueError(f'Font missing characters: {missing}')
    output.mkdir(parents=True, exist_ok=True)
    label_font = ImageFont.truetype(str(font_path), 12)
    metadata = dict(font=str(font_path), characters=''.join(chars), count=len(chars),
                    rasterization='Direct FreeType grayscale at each target size; no glyph resizing',
                    background=255, ink=0, resolutions={})
    for size in (32, 64, 128):
        margin = max(2, size // 16)
        # Shared font size and vertical baseline preserve relative glyph sizes.
        for em in range(size, 0, -1):
            font = ImageFont.truetype(str(font_path), em)
            boxes = [font.getbbox(c, anchor='ls') for c in chars]
            top = min(b[1] for b in boxes)
            bottom = max(b[3] for b in boxes)
            if bottom - top <= size - 2 * margin and max(b[2] - b[0] for b in boxes) <= size - 2 * margin:
                break
        baseline = (size - (bottom - top)) // 2 - top
        glyph_dir = output / f'{size}x{size}'
        glyph_dir.mkdir(exist_ok=True)
        tiles = []
        for char, box in zip(chars, boxes):
            tile = Image.new('L', (size, size), 255)
            x = (size - (box[2] - box[0])) // 2 - box[0]
            ImageDraw.Draw(tile).text((x, baseline), char, font=font, fill=0, anchor='ls')
            tile.save(glyph_dir / f'U+{ord(char):04X}.png')
            array = np.asarray(tile)
            assert array.min() < 255, f'Empty glyph: {char}'
            assert all(np.all(edge == 255) for edge in (array[0], array[-1], array[:, 0], array[:, -1])), f'Clipped glyph: {char}'
            tiles.append(tile)
        np.savez_compressed(output / f'glyphs_{size}x{size}.npz',
                            codepoints=np.array([ord(c) for c in chars]),
                            bitmaps=np.stack([np.asarray(t) for t in tiles]))
        columns, cell_w, cell_h, header = 16, max(size + 16, 64), size + 26, 54
        sheet = Image.new('RGB', (columns * cell_w, header + math.ceil(len(chars) / columns) * cell_h), 'white')
        draw = ImageDraw.Draw(sheet)
        draw.text((10, 8), f'DejaVu Sans | direct vector render {size}x{size} | {len(chars)} ASCII + Vietnamese glyphs', font=label_font, fill='black')
        draw.text((10, 29), f'Native pixels (1:1) | grayscale antialiasing | font size {em}px', font=label_font, fill='black')
        for index, (char, tile) in enumerate(zip(chars, tiles)):
            x, y = (index % columns) * cell_w, header + (index // columns) * cell_h
            draw.rectangle((x, y, x + cell_w - 1, y + cell_h - 1), outline='#dddddd')
            sheet.paste(tile, (x + (cell_w - size) // 2, y + 4))
            draw.text((x + 4, y + size + 7), f'U+{ord(char):04X}', font=label_font, fill='#444444')
        sheet.save(output / f'contact_sheet_{size}x{size}.png')
        metadata['resolutions'][size] = dict(font_size=em, baseline=baseline, preview_scale=1,
                                            shape=[len(chars), size, size])
    (output / 'metadata.json').write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + '\n')
    (output / 'README.md').write_text(
        '# Direct vector glyph rendering\n\n'
        'Source: DejaVu Sans vector outlines (see metadata.json for path). '
        'Each glyph is rasterized directly at 32, 64, or 128 pixels using Pillow/FreeType, '
        'with grayscale antialiasing, black ink and a white background. '
        'No 16x16 Unifont bitmap is used.\n\n'
        'Each resolution uses one font size and baseline for the entire character set; '
        'glyphs are horizontally centered without stretching. '
        'Each contact sheet shows native-size glyphs at 1:1 without resizing. '
        'Native PNGs are in the resolution folders. NPZ files contain uint8 bitmaps '
        'and corresponding Unicode codepoints; these are visualization artifacts, '
        'not model-ready pickle replacements.\n\n'
        'Regenerate from the repository root: `python scripts/render_highres_glyphs.py`.\n'
    )
    print(json.dumps(metadata['resolutions'], indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--font', type=Path, default=Path('/opt/conda/fonts/DejaVuSans.ttf'))
    parser.add_argument('--output', type=Path, default=Path('artifacts/highres_glyphs'))
    args = parser.parse_args()
    render(args.font, args.output)
