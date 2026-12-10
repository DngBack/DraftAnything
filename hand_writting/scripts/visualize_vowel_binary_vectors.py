"""Export native binary vowel vectors as offline viewer, PNG, SVG and NPZ."""
import argparse
import base64
import hashlib
import html
import json
import pickle
import unicodedata as ud
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

SIZES = (16, 32, 64, 128)
FAMILIES = {'A': 'aăâ', 'E': 'eê', 'O': 'oôơ', 'U': 'uư'}
# Vietnamese alphabetical tone order, including the base as reference.
TONES = ('', '\u0300', '\u0309', '\u0303', '\u0301', '\u0323')


def png_sheet(path, chars, bits, size, font_path, title, source_note='UniFont 16×16 gốc; các cỡ lớn dùng nearest-neighbor, giữ nguyên pixel nguồn.'):
    cell, columns, left, header = 8, 256, 230, 135
    rows = size * size // columns
    stride = max(120, rows * cell + 52)
    image = Image.new('RGB', (left + columns * cell + 25, header + len(chars) * stride), '#f2f5fa')
    d = ImageDraw.Draw(image)
    font = ImageFont.truetype(font_path, 18)
    small = ImageFont.truetype(font_path, 14)
    big = ImageFont.truetype(font_path, 36)
    d.text((20, 14), title, font=font, fill='#14243b')
    d.text((20, 44), f'{size}×{size} → {size*size:,} bits | 1 = đen (nét), 0 = trắng (nền) | ô 8×8 px', font=font, fill='#334155')
    d.text((20, 74), 'Flatten C-order; 256 bit/dòng hiển thị. Đọc trái → phải, trên → dưới; không gộp hay bỏ bit.', font=font, fill='#334155')
    d.text((20, 103), source_note, font=small, fill='#64748b')
    for i, (char, bitmap) in enumerate(zip(chars, bits)):
        y = header + i * stride
        d.rectangle((10, y, image.width-10, y+stride-8), fill='white')
        d.text((24, y+10), char, font=big, fill='#14243b')
        d.text((24, y+58), f'U+{ord(char):04X}', font=small, fill='#475569')
        glyph = Image.fromarray((255 * (1-bitmap)).astype('uint8')).resize((80, 80), Image.Resampling.NEAREST)
        image.paste(glyph.convert('RGB'), (123, y+12))
        flat = bitmap.ravel(order='C')
        strip = Image.fromarray((255*(1-flat.reshape(-1, columns))).astype('uint8'))
        strip = strip.resize((columns*cell, rows*cell), Image.Resampling.NEAREST).convert('RGB')
        grid = ImageDraw.Draw(strip)
        for x in range(0, strip.width, cell):
            grid.line((x, 0, x, strip.height), fill='#aeb8c5')
        for yy in range(0, strip.height, cell):
            grid.line((0, yy, strip.width, yy), fill='#aeb8c5')
        image.paste(strip, (left, y+22))
        d.text((left, y+25+rows*cell), f'index 0 → {len(flat)-1} | {int(flat.sum())} bit = 1', font=small, fill='#64748b')
    image.save(path, optimize=True)


def svg_sheet(path, chars, bits, size, title):
    cell, left, stride, top = 16, 224, 80, 112
    length = size*size
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{left+length*cell+20}" height="{top+len(chars)*stride}">',
             '<defs><pattern id="grid" width="16" height="16" patternUnits="userSpaceOnUse"><path d="M16 0H0V16" fill="none" stroke="#94a3b8" stroke-width="1"/></pattern></defs>',
             '<rect width="100%" height="100%" fill="white"/>',
             f'<g font-family="DejaVu Sans,sans-serif" fill="#14243b"><text x="16" y="28" font-size="20">{html.escape(title)}</text>',
             f'<text x="16" y="56" font-size="16">{size}×{size} → {length} bits; C-order; black=1, white=0; 16px square cells; one unbroken vector per glyph</text>']
    for i, (char, bitmap) in enumerate(zip(chars, bits)):
        y = top+i*stride
        parts += [f'<text x="16" y="{y+17}" font-size="30">{char}</text>',
                  f'<text x="70" y="{y+15}" font-size="14">U+{ord(char):04X}</text>']
        flat = bitmap.ravel(order='C')
        padded = np.r_[0, flat, 0].astype('int8')
        starts = np.flatnonzero(np.diff(padded) == 1)
        ends = np.flatnonzero(np.diff(padded) == -1)
        for a, b in zip(starts, ends):
            parts.append(f'<rect x="{left+int(a)*cell}" y="{y}" width="{int(b-a)*cell}" height="16" fill="#111827"/>')
        parts += [f'<rect x="{left}" y="{y}" width="{length*cell}" height="16" fill="url(#grid)" stroke="#94a3b8"/>',
                  f'<text x="{left}" y="{y+38}" font-size="12">index 0 → {length-1}</text>']
    path.write_text('\n'.join(parts+['</g></svg>']), encoding='utf-8')


VIEWER = '''<!doctype html><html lang="vi"><meta charset="utf-8"><title>Flattened binary glyph vectors</title>
<style>*{box-sizing:border-box}body{margin:24px;font:15px system-ui;background:#f2f5fa;color:#14243b}h1{font-size:26px}p{max-width:1150px;line-height:1.6}header{position:sticky;top:0;background:#f2f5fa;z-index:3;padding:8px 0 16px}select,input{font:inherit;margin-right:20px}section{background:white;border:1px solid #cbd5e1;border-radius:8px;padding:14px;margin:20px 0}h2{font-size:18px}.scroll{overflow-x:auto;position:relative;border:1px solid #cbd5e1}.track{position:relative}canvas{position:sticky;left:0;display:block}a{color:#2257b2}.hint{color:#52647b}#hover{min-height:24px;font-family:monospace}</style>
<h1>Nguyên âm có thanh dấu · flattened binary vectors</h1>
<p>Mỗi ký tự một hàng; mỗi bit là một ô vuông. <b>Đen = 1 (nét), trắng = 0 (nền).</b> __SOURCE_DESCRIPTION__ Gồm chữ base (thanh ngang) và đầy đủ năm thanh dấu để đối chiếu.</p>
<p>Thứ tự: A → Ă → Â; E → Ê; O → Ô → Ơ; U → Ư. Trong mỗi chữ: ngang (base) → huyền → hỏi → ngã → sắc → nặng. Flatten theo hàng: index = y × N + x. __GRID_DESCRIPTION__</p>
<header><label>Họ <select id="family"><option>A</option><option>E</option><option>O</option><option>U</option></select></label><label>Kiểu <select id="case"><option value="lower">Chữ thường</option><option value="upper">Chữ hoa</option></select></label><label>Ô vuông <select id="cell"><option>12</option><option selected>16</option><option>24</option><option>32</option></select>px</label><label><input id="digits" type="checkbox" checked>Hiện 0/1</label><div id="hover">Di chuột trên ô để xem index, tọa độ pixel gốc và giá trị.</div></header>
<main id="panels"></main>
<p class="hint">Cuộn ngang từng bảng để xem toàn bộ vector; nhãn và bitmap luôn ở bên trái. PNG ngắt dòng sau 256 bit để dễ xem tổng thể; SVG giữ vector trên một hàng, ô 16 px. Tất cả chạy offline.</p>
<script>const DATA=__DATA__;
const $=id=>document.getElementById(id);let renderers=[];
function decode(s,n){const raw=atob(s);return Uint8Array.from({length:n},(_,i)=>(raw.charCodeAt(i>>3)>>(7-(i&7)))&1)}
function build(){renderers=[];$('panels').replaceChildren();const key=$('family').value+'_'+$('case').value, group=DATA.groups[key],cell=+$('cell').value;
for(const size of [16,32,64,128]){const length=size*size, vectors=group.vectors[size].map(s=>decode(s,length));
const section=document.createElement('section');section.innerHTML=`<h2>${size}×${size} → ${length.toLocaleString()} bit · ${group.chars.length} ký tự</h2><p><a href="png/${key}_${size}.png">PNG ngắt dòng</a> · <a href="svg/${key}_${size}.svg">SVG một hàng</a></p><div class="scroll"><div class="track"><canvas></canvas></div></div>`;$('panels').append(section);
const scroll=section.querySelector('.scroll'),track=section.querySelector('.track'),canvas=section.querySelector('canvas'),ctx=canvas.getContext('2d');const left=200, stride=68,top=32,height=top+group.chars.length*stride;track.style.width=(left+length*cell+20)+'px';track.style.height=height+'px';
function draw(){const w=scroll.clientWidth,dpr=devicePixelRatio||1;canvas.style.width=w+'px';canvas.style.height=height+'px';canvas.width=w*dpr;canvas.height=height*dpr;ctx.setTransform(dpr,0,0,dpr,0,0);ctx.fillStyle='white';ctx.fillRect(0,0,w,height);const offset=scroll.scrollLeft;const start=Math.max(0,Math.floor(offset/cell)),end=Math.min(length,Math.ceil((offset+w-left)/cell));
ctx.font='11px monospace';ctx.fillStyle='#64748b';for(let j=start;j<end;j++){if(j%16===0)ctx.fillText(j,left+j*cell-offset,18)}
vectors.forEach((v,i)=>{const y=top+i*stride;for(let j=start;j<end;j++){const x=left+j*cell-offset;if(x+cell<=left)continue;ctx.fillStyle=v[j]?'#111827':'#ffffff';ctx.fillRect(x,y,cell,cell);ctx.strokeStyle='#aeb8c5';ctx.strokeRect(x+.5,y+.5,cell-1,cell-1);if($('digits').checked){ctx.font=(cell<16?'9':'11')+'px monospace';ctx.fillStyle=v[j]?'white':'#66758a';ctx.fillText(v[j],x+cell/2-3.3,y+cell/2+4)}}ctx.fillStyle='#f1f5f9';ctx.fillRect(0,y-6,left,stride-3);ctx.font='28px system-ui';ctx.fillStyle='#14243b';ctx.fillText(group.chars[i],12,y+25);ctx.font='11px monospace';ctx.fillText('U+'+group.chars[i].codePointAt(0).toString(16).toUpperCase(),12,y+45);const bit=v;for(let py=0;py<size;py++)for(let px=0;px<size;px++){ctx.fillStyle=bit[py*size+px]?'#111827':'white';ctx.fillRect(100+px*48/size,y+py*48/size,48/size+.1,48/size+.1)}})}
scroll.addEventListener('scroll',draw,{passive:true});canvas.addEventListener('mousemove',e=>{const r=canvas.getBoundingClientRect(),x=e.clientX-r.left,y=e.clientY-r.top,i=Math.floor((y-top)/stride),j=Math.floor((x-left+scroll.scrollLeft)/cell);if(x>=left&&i>=0&&i<vectors.length&&j>=0&&j<length&&y-top-i*stride<cell){$('hover').textContent=`${group.chars[i]} | ${size}×${size} | index ${j} | pixel (y=${Math.floor(j/size)}, x=${j%size}) | bit=${vectors[i][j]}`}});renderers.push(draw);draw()}}
for(const id of ['family','case','cell'])$(id).addEventListener('change',build);$('digits').addEventListener('change',()=>renderers.forEach(f=>f()));window.addEventListener('resize',()=>renderers.forEach(f=>f()));build();
</script></html>'''


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=Path('artifacts/glyph_resolution_v4'))
    parser.add_argument('--output', type=Path, default=Path('artifacts/unifont_vowel_binary_vectors'))
    parser.add_argument('--glyph-source', choices=('unifont', 'dejavu'), default='unifont')
    parser.add_argument('--glyphs', type=Path, default=Path('VATr-pp/files/vietnamese/unifont.pickle'))
    parser.add_argument('--update', action='store_true', help='Regenerate existing exports in the output directory')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=args.update)
    for sub in ('png', 'svg', 'data'):
        (args.output/sub).mkdir(exist_ok=args.update)
    manifest = json.loads((args.source/'manifest.json').read_text())
    lookups, hashes = {}, {}
    unifont = args.glyph_source == 'unifont'
    original = None
    if unifont:
        source_hash = hashlib.sha256(args.glyphs.read_bytes()).hexdigest()
        assert source_hash == manifest['source_glyph_sha256']
        original = {int(s['idx'][0]): np.asarray(s['mat']) for s in pickle.loads(args.glyphs.read_bytes())}
        assert all(m.shape == (16,16) and np.isin(m, [0,1]).all() for m in original.values())
        (args.output/'source_unifont.pickle').write_bytes(args.glyphs.read_bytes())
    for size in SIZES:
        if unifont:
            hashes[str(size)] = source_hash
            factor = size//16
            lookups[size] = {cp: np.repeat(np.repeat(m.astype('uint8'), factor, axis=0), factor, axis=1) for cp,m in original.items()}
            continue
        path = args.source/f'V{size}'/'glyphs.pickle'
        hashes[str(size)] = hashlib.sha256(path.read_bytes()).hexdigest()
        assert hashes[str(size)] == manifest['arms'][f'V{size}']['sha256']
        # Trusted, local project artifact; not an external pickle.
        lookups[size] = {int(s['idx'][0]): np.asarray(s['mat'], dtype=np.uint8)
                         for s in pickle.loads(path.read_bytes())}
    data = {'groups': {}}
    count = 0
    for family, bases in FAMILIES.items():
        for case in ('lower', 'upper'):
            chars = [ud.normalize('NFC', (b.upper() if case=='upper' else b)+t) for b in bases for t in TONES]
            assert len(chars) == len(set(chars))
            count += len(chars)
            key = family+'_'+case
            data['groups'][key] = {'chars': chars, 'vectors': {}}
            title = f'Họ {family} · '+('chữ hoa' if case=='upper' else 'chữ thường')
            for size in SIZES:
                bits = np.stack([lookups[size][ord(c)] for c in chars])
                assert bits.shape == (len(chars), size, size)
                assert np.isin(bits, [0, 1]).all() and np.all(bits.sum(axis=(1,2)) > 0)
                flat = bits.reshape(len(chars), -1)
                packed = [base64.b64encode(np.packbits(v, bitorder='big')).decode() for v in flat]
                for v, encoded in zip(flat, packed):
                    assert np.array_equal(v, np.unpackbits(np.frombuffer(base64.b64decode(encoded), dtype='uint8'), bitorder='big'))
                data['groups'][key]['vectors'][size] = packed
                np.savez_compressed(args.output/'data'/f'{key}_{size}.npz', chars=np.array(chars), codepoints=np.array([ord(c) for c in chars]), bitmaps=bits, flattened=flat)
                note = 'UniFont 16×16 gốc; các cỡ lớn dùng nearest-neighbor, giữ nguyên pixel nguồn.' if unifont else 'DejaVu V16/V32/V64/V128: raster trực tiếp cùng font; nhãn trái là bitmap thực tế.'
                png_sheet(args.output/'png'/f'{key}_{size}.png', chars, bits, size, manifest['font'], title, note)
                svg_sheet(args.output/'svg'/f'{key}_{size}.svg', chars, bits, size, title)
            print(key, ''.join(chars), flush=True)
    assert count == 120
    source_description = 'Nguồn: bitmap UniFont 16×16 gốc. Cỡ 32/64/128 lặp pixel bằng nearest-neighbor ×2/×4/×8, không raster lại hay thêm chi tiết. Cosine phải giữ nguyên giữa các cỡ.' if unifont else 'Nguồn: DejaVu Sans raster trực tiếp tại 16/32/64/128, threshold 112/255; không phải UniFont.'
    grid_description = 'Flatten sau bước repeat tương ứng, trước Linear; 16×16 là đầu vào gốc của tác giả.' if unifont else 'Vector native trước repeat của loader, trước Linear.'
    page = VIEWER.replace('__DATA__', json.dumps(data, ensure_ascii=False)).replace('__SOURCE_DESCRIPTION__',source_description).replace('__GRID_DESCRIPTION__',grid_description)
    (args.output/'index.html').write_text(page, encoding='utf-8')
    metadata = dict(source=str(args.source), source_sha256=hashes, font=manifest['font'], font_sha256=manifest['font_sha256'], geometry=manifest['geometry'], threshold=manifest['threshold'], flatten_order='C', ink=1, background=0, resolutions=SIZES, characters=count, groups={k:v['chars'] for k,v in data['groups'].items()}, tone_order=['ngang (base)','huyền','hỏi','ngã','sắc','nặng'], png_cell_px=8, png_wrap_bits=256, svg_cell_px=16)
    metadata['glyph_source'] = args.glyph_source
    metadata['source_description'] = source_description
    if unifont:
        metadata.update(source=str(args.glyphs),font='GNU UniFont source bitmap',font_sha256=None,geometry=None,threshold=None,native_size=16,resize='nearest-neighbor integer pixel repetition',label_font=manifest['font'])
    (args.output/'metadata.json').write_text(json.dumps(metadata, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
    readme = '''# Flattened binary vectors — nguyên âm có thanh dấu

Mở `index.html` bằng trình duyệt: chọn họ, hoa/thường, kích thước ô 12–32 px;
bốn độ phân giải hiển thị cùng lúc, vector một hàng có cuộn ngang, bitmap và
nhãn cố định. Có thể bật/tắt số 0/1 và di chuột để xem index/toạ độ pixel.
Không cần server hay mạng.

120 ký tự gồm chữ base và các thanh dấu, chia 8 nhóm: A/a (18 mỗi nhóm),
E/e (12), O/o (18), U/u (12). Không gồm I hay Y. Thứ tự tiếng Việt: a/ă/â,
e/ê, o/ô/ơ, u/ư; thanh ngang (base), huyền, hỏi, ngã, sắc, nặng; NFC.

Nguồn: V16/V32/V64/V128 trong `artifacts/glyph_resolution_v4`, đã kiểm tra
SHA256 theo manifest. Cùng DejaVu Sans, raster trực tiếp ở từng độ phân giải,
threshold 112/255. Không dùng bitmap UniFont phóng lớn. Giữ bitmap native
trước nearest-repeat của loader và trước Linear. Mỗi phần tử là đúng 0 hoặc 1.
Flatten C-order: index=y*N+x, nét=1 (đen), nền=0 (trắng).

- `png/`: 32 ảnh, mỗi ký tự một khối hàng, vector ngắt sau 256 bit, ô 8×8 px;
  không giảm mẫu; đọc trái sang phải rồi xuống dòng tiếp.
- `svg/`: 32 ảnh vector, mỗi ký tự đúng một hàng không ngắt, ô 16×16 px.
  SVG 128 có bề rộng lớn; viewer HTML là cách thuận tiện để cuộn xem.
- `data/`: 32 NPZ chứa chars, codepoints, bitmaps và flattened uint8.
- `metadata.json`: thứ tự ký tự, hash nguồn, thông số render và cách biểu diễn.

Tái tạo từ repo root (chọn thư mục output mới):
`/opt/conda/bin/python scripts/visualize_vowel_binary_vectors.py --output artifacts/vowel_binary_vectors_new`
'''
    if unifont:
        readme = readme.replace('Nguồn: V16/V32/V64/V128 trong `artifacts/glyph_resolution_v4`, đã kiểm tra\nSHA256 theo manifest. Cùng DejaVu Sans, raster trực tiếp ở từng độ phân giải,\nthreshold 112/255. Không dùng bitmap UniFont phóng lớn. Giữ bitmap native\ntrước nearest-repeat của loader và trước Linear.', 'Nguồn: `VATr-pp/files/vietnamese/unifont.pickle`, SHA256 khớp manifest thí nghiệm.\nLấy nguyên bitmap UniFont 16×16; cỡ 32/64/128 chỉ repeat pixel ×2/×4/×8\nbằng nearest-neighbor, không đổi glyph, không antialias hay threshold lại.\nFlatten sau repeat, trước Linear. Đầu vào repo tác giả gốc là 16×16.\nCosine giữa các ký tự phải bất biến qua các cỡ này. DejaVu chỉ dùng cho nhãn.')
        readme = readme.replace('artifacts/vowel_binary_vectors_new','artifacts/unifont_vowel_binary_vectors_new')
    (args.output/'README.md').write_text(readme, encoding='utf-8')
    print(f'Saved {count} characters, 32 PNG, 32 SVG, 32 NPZ and offline viewer to {args.output}', flush=True)


if __name__ == '__main__':
    main()
