"""Render and audit the six native glyph arms, without opening test images."""
import argparse
import csv
import hashlib
import itertools
import json
import math
import pickle
import platform
import unicodedata as ud
from pathlib import Path

import numpy as np
import PIL
from PIL import Image, ImageDraw, ImageFont, features
from fontTools.ttLib import TTFont

ARMS = ('U16', 'V16', 'V32', 'V64', 'V128', 'V128_to_16')
TONES = ('', '\u0300', '\u0301', '\u0309', '\u0303', '\u0323')


def vowels():
    return [ud.normalize('NFC', b+t) for base in 'aăâeêioôơuưy'
            for b in (base, base.upper()) for t in TONES]


def sha(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def write(path, obj):
    Path(path).write_text(json.dumps(obj, ensure_ascii=False, indent=2)+'\n')


def render(chars, font_path):
    with TTFont(font_path) as face:
        cmap = face.getBestCmap()
        missing = [f'U+{ord(c):04X}' for c in chars if ord(c) not in cmap]
        if missing:
            raise ValueError(f'Font missing characters: {missing}')
    # Choose ONE scale and baseline on the shared grid, accounting for native
    # FreeType hinting at every resolution, including 16. No per-arm fit.
    for em in range(128, 0, -1):
        faces = {size: ImageFont.truetype(str(font_path), round(em*size/128))
                 for size in (16,32,64,128)}
        boxes = {size: [font.getbbox(c, anchor='ls') for c in chars]
                 for size,font in faces.items()}
        candidates = []
        for baseline in range(8,121):
            valid = all(min(round(baseline*size/128)+b[1] for b in boxes[size]) >= max(1,size//16)
                        and max(round(baseline*size/128)+b[3] for b in boxes[size]) <= size-max(1,size//16)
                        and max(b[2]-b[0] for b in boxes[size]) <= size-2*max(1,size//16)
                        for size in faces)
            if valid:
                top = min(b[1] for b in boxes[128])
                bottom = max(b[3] for b in boxes[128])
                candidates.append((abs(baseline+(top+bottom)/2-64),baseline))
        if candidates:
            baseline = min(candidates)[1]
            break
    else:
        raise ValueError('No common unclipped layout')
    result, geometry = {}, {}
    for size in (16, 32, 64, 128):
        scale = size/128
        font = ImageFont.truetype(str(font_path), round(em*scale))
        base = round(baseline*scale)
        tiles = []
        for c in chars:
            box = font.getbbox(c, anchor='ls')
            x = round((size-(box[2]-box[0]))/2-box[0])
            tile = Image.new('L', (size, size), 0)
            ImageDraw.Draw(tile).text((x, base), c, font=font, fill=255, anchor='ls')
            tiles.append(np.asarray(tile))
        result[size] = np.stack(tiles)
        geometry[size] = dict(em=round(em*scale), baseline=base,
                              em_rounding_error=round(em*scale)-em*scale,
                              baseline_rounding_error=base-baseline*scale)
    return result, geometry


def components(bitmap):
    # Eight-connected components are a diagnostic, never a recognition verdict.
    remaining = set(zip(*np.where(bitmap > 0)))
    count = 0
    while remaining:
        pending = [remaining.pop()]; count += 1
        while pending:
            y, x = pending.pop()
            for dy, dx in itertools.product((-1, 0, 1), repeat=2):
                neighbor = (y+dy, x+dx)
                if neighbor in remaining:
                    remaining.remove(neighbor); pending.append(neighbor)
    return count


def sheet(path, chars, bitmaps, font_path, title):
    size = bitmaps.shape[-1]
    width, height, cols = max(76, size+12), size+24, 12
    image = Image.new('RGB', (cols*width, 40+math.ceil(len(chars)/cols)*height), 'white')
    draw = ImageDraw.Draw(image)
    font = ImageFont.truetype(str(font_path), 11)
    draw.text((6, 8), title+' | native pixels 1:1', font=font, fill='black')
    for i, (c, bitmap) in enumerate(zip(chars, bitmaps)):
        x, y = i%cols*width, 40+i//cols*height
        image.paste(Image.fromarray(np.uint8((1-bitmap)*255)), (x+(width-size)//2, y))
        draw.text((x+3, y+size+2), f'U+{ord(c):04X}', font=font, fill='black')
    image.save(path)


def prepare(manifest_path, font_path, output, threshold=112):
    if not 1 <= threshold <= 255:
        raise ValueError('threshold must be in [1,255]')
    if output.exists():
        raise FileExistsError(f'Choose a fresh artifact directory: {output}')
    manifest = json.loads(manifest_path.read_text())
    alphabet = manifest['alphabet']
    if ud.normalize('NFC', alphabet) != alphabet or len(set(alphabet)) != len(alphabet):
        raise ValueError('Model alphabet must contain unique NFC codepoints')
    chars = list(dict.fromkeys(alphabet+''.join(vowels())+'Đđ'))
    source = {s['idx'][0]: np.asarray(s['mat'], dtype=np.float32)
              for s in pickle.load(open(manifest['glyph_path'], 'rb'))}
    missing = [c for c in chars if ord(c) not in source]
    if missing:
        raise ValueError(f'Unifont missing audit/model inventory: {missing}')
    raw, geometry = render(chars, font_path)
    # Fixed loss-of-detail control: grayscale LANCZOS first, threshold second.
    down = np.stack([np.asarray(Image.fromarray(t).resize((16, 16), Image.Resampling.LANCZOS))
                     for t in raw[128]])
    bitmaps = {'U16': np.stack([source[ord(c)] for c in chars])}
    bitmaps.update({f'V{s}': (raw[s] >= threshold).astype(np.float32) for s in raw})
    bitmaps['V128_to_16'] = (down >= threshold).astype(np.float32)
    output.mkdir(parents=True)
    inventory = dict(alphabet=alphabet, audit_characters=''.join(chars), vowel_count=len(vowels()),
                     normalization='NFC', codepoints=[ord(c) for c in chars])
    write(output/'inventory.json', inventory)
    meta = dict(version=1, source_manifest=str(manifest_path.resolve()), source_manifest_sha256=sha(manifest_path),
                source_glyph_sha256=sha(manifest['glyph_path']), font=str(font_path.resolve()), font_sha256=sha(font_path),
                python=platform.python_version(), pillow=PIL.__version__, numpy=np.__version__,
                freetype=features.version_module('freetype2'), geometry=geometry, threshold=threshold,
                ink=1, background=0, rasterization='binary; direct FreeType grayscale then threshold',
                downsample='Pillow LANCZOS grayscale 128->16 before identical threshold',
                common_grid='128x128 nearest repeat; no normalization beyond float32 [0,1]', arms={})
    audit, pairs_by_arm = [], {}
    for arm in ARMS:
        mats = bitmaps[arm]
        if mats.shape[1:] != ((16,16) if arm in ('U16','V128_to_16') else (int(arm[1:]),)*2):
            raise ValueError(f'Unexpected shape {arm}: {mats.shape}')
        if not set(np.unique(mats)) <= {0, 1}:
            raise ValueError('Main matrix requires binary input')
        folder = output/arm; folder.mkdir()
        glyph_path = folder/'glyphs.pickle'
        with glyph_path.open('wb') as handle:
            pickle.dump([{'idx': [ord(c)], 'mat': m.astype(bool)} for c, m in zip(chars, mats)], handle)
        sheet(folder/'contact_sheet.png', chars, mats, font_path, arm)
        hashes = {}
        for c, m in zip(chars, mats):
            digest = hashlib.sha256(m.tobytes()).hexdigest()
            hashes.setdefault(digest, []).append(c)
            rows = np.flatnonzero(m.any(axis=1))
            row_gaps = np.diff(rows)-1
            audit.append(dict(components_8=components(m), largest_empty_row_gap=int(max(row_gaps,default=0)), bitmap_sha256=digest, arm=arm, character=c, codepoint=f'U+{ord(c):04X}', resolution=len(m),
                              font='Unifont source' if arm=='U16' else str(font_path), rasterization=meta['rasterization'],
                              ink_pixels=int(m.sum()), empty_unexpected=bool(not m.any() and not c.isspace()),
                              touches_border=bool(m[0].any() or m[-1].any() or m[:,0].any() or m[:,-1].any()),
                              ))
        # Compare only different tones of the same vowel form/case, on one 128 grid.
        common = np.repeat(np.repeat(mats, 128//mats.shape[-1], 1), 128//mats.shape[-1], 2)
        lookup = {c: i for i,c in enumerate(chars)}
        pairs = []
        for group in [vowels()[i:i+6] for i in range(0,144,6)]:
            for a,b in itertools.combinations(group,2):
                distance = float(np.mean(np.abs(common[lookup[a]]-common[lookup[b]])))
                pairs.append(dict(a=a,b=b,mean_absolute_difference_128=distance))
        pairs.sort(key=lambda r: (r['mean_absolute_difference_128'],r['a'],r['b']))
        pairs_by_arm[arm] = pairs
        write(folder/'tone_pairs.json', pairs)
        panel_chars = [c for row in pairs[:24] for c in (row['a'],row['b'])]
        sheet(folder/'nearest_pairs.png', panel_chars, mats[[lookup[c] for c in panel_chars]], font_path, arm+' closest tone pairs')
        issues = [r for r in audit if r['arm']==arm]
        meta['arms'][arm] = dict(path=str(glyph_path.resolve()), sha256=sha(glyph_path), native_size=mats.shape[-1],
                                 empty_unexpected=[r['character'] for r in issues if r['empty_unexpected']],
                                 border_contacts=[r['character'] for r in issues if r['touches_border']],
                                 duplicate_groups=[v for v in hashes.values() if len(v)>1],
                                 blank_space=not bool(mats[lookup[' ']].any()) if ' ' in lookup else None)
    with (output/'audit.csv').open('w') as f:
        writer=csv.DictWriter(f,fieldnames=list(audit[0]));writer.writeheader();writer.writerows(audit)
    fixed = {tuple(sorted((r['a'],r['b']))) for rows in pairs_by_arm.values() for r in rows[:24]}
    fixed.update(tuple(sorted(p)) for p in [('ă','ắ'),('ẳ','ẵ'),('ẩ','ẫ'),('ở','ỡ')])
    write(output/'fixed_hard_pairs.json', dict(method='union of closest 24 tone pairs per arm plus plan examples; frozen before training/test',
                                              pairs=sorted(fixed)))
    write(output/'manifest.json', meta)
    print(json.dumps({k:{n:v for n,v in row.items() if n not in ('path','sha256')} for k,row in meta['arms'].items()}, ensure_ascii=False,indent=2))


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest',type=Path,default=Path('files/vietnamese/manifest.json'))
    p.add_argument('--font',type=Path,default=Path('/opt/conda/fonts/DejaVuSans.ttf'))
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--threshold',type=int,default=112)
    a=p.parse_args();prepare(a.manifest,a.font,a.output,a.threshold)
