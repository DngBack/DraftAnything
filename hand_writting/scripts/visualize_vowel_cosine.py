"""Compute exhaustive within-group cosine and export linked comparison visuals."""
import argparse
import base64
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

SIZES = (16, 32, 64, 128)


def write_csv(path, rows):
    with path.open('w', encoding='utf-8-sig', newline='') as f:
        csv.writer(f).writerows(rows)


def color(value):
    low, high = np.array([245, 248, 255]), np.array([26, 61, 152])
    return tuple(np.rint(low+(high-low)*value).astype(int))


def heatmaps(path, chars, matrices, title, font_path):
    cell, panel, top, left = 31, 700, 85, 62
    image = Image.new('RGB', (1400, 1500), 'white')
    d = ImageDraw.Draw(image)
    font = ImageFont.truetype(font_path, 18)
    small = ImageFont.truetype(font_path, 9)
    d.text((20, 10), title+' · cosine similarity · binary flattened vectors', font=font, fill='#14243b')
    d.text((20, 39), 'Thang màu cố định 0–1; đối xứng; đường chéo = 1. Mỗi ô là một cặp ký tự.', font=font, fill='#475569')
    for p, size in enumerate(SIZES):
        x0, y0 = (p%2)*panel+left, (p//2)*700+top+50
        matrix = matrices[size]
        d.text((x0, y0-65), f'{size}×{size} → {size*size:,} bits', font=font, fill='#14243b')
        for i, char in enumerate(chars):
            d.text((x0+i*cell+8, y0-26), char, font=font, fill='#14243b')
            d.text((x0-30, y0+i*cell+4), char, font=font, fill='#14243b')
            for j in range(len(chars)):
                score=float(matrix[i,j]); x,y=x0+j*cell,y0+i*cell
                d.rectangle((x,y,x+cell-1,y+cell-1),fill=color(score),outline='#cbd5e1')
                d.text((x+3,y+10),f'{score:.2f}',font=small,fill='white' if score>.65 else '#14243b')
    for i in range(400):
        d.line((40+i,1450,40+i,1470),fill=color(i/399))
    d.text((40,1420),'0                  cosine similarity                   1',font=font,fill='#14243b')
    image.save(path)


def comparison_png(path, chars, bits, i, j, size, score, font_path):
    cell, cols, left = 8, 256, 190
    rows=size*size//cols
    stride=max(130,rows*cell+45)
    image=Image.new('RGB',(left+cols*cell+25,135+2*stride),'white')
    d=ImageDraw.Draw(image); font=ImageFont.truetype(font_path,18); big=ImageFont.truetype(font_path,32)
    d.text((20,15),f'{chars[i]} / {chars[j]} · {size}×{size} · cosine = {score:.10f}',font=font,fill='#14243b')
    d.text((20,47),'Flatten C-order; 256 bit/dòng; ô 8 px. Đen=1, trắng=0. Đỏ: bit khác nhau giữa hai vector.',font=font,fill='#475569')
    a,b=bits[i].ravel(),bits[j].ravel(); different=a!=b
    d.text((20,79),f'{int(different.sum())} bit khác nhau / {size*size}; cùng vị trí index giữa hai khối.',font=font,fill='#475569')
    for k,idx in enumerate((i,j)):
        y=125+k*stride
        d.text((20,y+8),chars[idx],font=big,fill='#14243b')
        glyph=Image.fromarray(np.uint8(255*(1-bits[idx]))).resize((80,80),Image.Resampling.NEAREST)
        image.paste(glyph.convert('RGB'),(85,y))
        pixels=np.repeat((255*(1-bits[idx].reshape(-1,cols)))[...,None],3,axis=2).astype('uint8')
        strip=Image.fromarray(pixels).resize((cols*cell,rows*cell),Image.Resampling.NEAREST)
        grid=ImageDraw.Draw(strip)
        for x in range(0,strip.width,cell):grid.line((x,0,x,strip.height),fill='#aeb8c5')
        for yy in range(0,strip.height,cell):grid.line((0,yy,strip.width,yy),fill='#aeb8c5')
        for index in np.flatnonzero(different):
            x,yy=int(index%cols)*cell,int(index//cols)*cell
            grid.rectangle((x,yy,x+cell-1,yy+cell-1),outline='#ef4444',width=1)
        image.paste(strip,(left,y))
    image.save(path)


PAGE = '''<!doctype html><html lang="vi"><meta charset="utf-8"><title>Cosine similarity · vowel glyphs</title>
<style>*{box-sizing:border-box}body{font:15px system-ui;margin:24px;background:#f2f5fa;color:#14243b}h1{font-size:26px}p{line-height:1.6}header{position:sticky;top:0;z-index:4;background:#f2f5fa;padding:12px 0}select,button{font:inherit;margin-right:16px;padding:5px}section{background:white;padding:18px;margin:20px 0;border:1px solid #cbd5e1;border-radius:8px}.heatmaps{display:grid;grid-template-columns:repeat(auto-fit,minmax(520px,1fr));gap:16px}.heat{overflow:auto}h2{font-size:19px}a{color:#2257b2}.scroll{position:relative;overflow-x:auto;border:1px solid #cbd5e1}.track{position:relative}.strip{position:sticky;left:0;display:block}.stat{font-family:monospace}.legend{display:inline-block;width:200px;height:14px;background:linear-gradient(to right,#f5f8ff,#1a3d98);vertical-align:middle}#hover{min-height:24px}</style>
<h1>Cosine similarity giữa các glyph nguyên âm</h1>
<p>8 nhóm hoa/thường, 4 độ phân giải; gồm chữ base và đủ năm thanh dấu. <b>Bấm một ô heatmap để chọn cặp ký tự</b>; hai vector của cặp đó sẽ hiện bên dưới ở cả bốn độ phân giải. Có thể chọn bằng danh sách và tải ảnh đối chiếu PNG.</p>
<p>cos(a,b) = (a·b) / (‖a‖₂ ‖b‖₂). Tính trên binary flattened vector, float64, trước Linear; không căn chỉnh lại glyph. __SOURCE_DESCRIPTION__ Thang màu chung: 0 <span class="legend"></span> 1. Điểm cao biểu thị mức trùng nét trên cùng lưới.</p>
<header><label>Nhóm <select id="group"></select></label><label>Ký tự 1 <select id="a"></select></label><label>Ký tự 2 <select id="b"></select></label><label>Ô <select id="cell"><option>12</option><option selected>16</option><option>24</option><option>32</option></select>px</label><label><input type="checkbox" id="digits" checked> Hiện 0/1</label><div id="hover">Di chuột lên heatmap để xem điểm; bấm để xem vector.</div></header>
<div id="heatmaps" class="heatmaps"></div><h2 id="pairtitle"></h2><div id="pairs"></div>
<p>Khung vector: mỗi ký tự một hàng cuộn ngang, đen=1, trắng=0, viền đỏ=hai bit khác nhau. PNG tải về ngắt dòng sau 256 bit, giữ đủ phần tử; thứ tự đọc trái→phải, trên→dưới. Nhãn và bitmap nằm cố định bên trái.</p>
<p><a href="all_pairs.csv">CSV mọi cặp, mọi độ phân giải</a> · <a href="pairs_across_resolutions.csv">CSV đối chiếu bốn độ phân giải</a> · <a href="summary.csv">Thống kê</a> · <a href="README.md">Hướng dẫn</a></p>
<script>const DATA=__DATA__;const $=id=>document.getElementById(id);let redraw=[],hmDraw=[];
const names={A_lower:'A · chữ thường',A_upper:'A · chữ hoa',E_lower:'E · chữ thường',E_upper:'E · chữ hoa',O_lower:'O · chữ thường',O_upper:'O · chữ hoa',U_lower:'U · chữ thường',U_upper:'U · chữ hoa'};
for(const key of Object.keys(DATA)){const o=document.createElement('option');o.value=key;o.textContent=names[key];$('group').append(o)}
function bits(s,n){let raw=atob(s);return Uint8Array.from({length:n},(_,i)=>(raw.charCodeAt(i>>3)>>(7-(i&7)))&1)}
function rgb(v){return `rgb(${[245,248,255].map((x,i)=>Math.round(x+([26,61,152][i]-x)*v)).join(',')})`}
function setup(){const g=DATA[$('group').value];for(const id of ['a','b']){$(id).replaceChildren();g.chars.forEach((c,i)=>{const o=document.createElement('option');o.value=i;o.textContent=c;$(id).append(o)})}$('b').value=1;buildHeatmaps();compare()}
function buildHeatmaps(){hmDraw=[];$('heatmaps').replaceChildren();const key=$('group').value,g=DATA[key],n=g.chars.length;
for(const size of [16,32,64,128]){const section=document.createElement('section');section.className='heat';section.innerHTML=`<h2>${size}×${size} · ${n*(n-1)/2} cặp khác nhau</h2><canvas></canvas><p><a href="matrices/${key}_${size}.csv">CSV ma trận</a> · <a href="pairs/${key}_${size}.csv">CSV cặp, giảm dần cosine</a> · <a href="heatmaps/${key}.png">PNG cả bốn heatmap</a></p>`;$('heatmaps').append(section);const c=section.querySelector('canvas'),ctx=c.getContext('2d'),cell=30,left=36,top=36,w=left+n*cell+3;c.width=w*2;c.height=w*2;c.style.width=w+'px';c.style.height=w+'px';ctx.scale(2,2);
function draw(){ctx.fillStyle='white';ctx.fillRect(0,0,w,w);ctx.font='15px system-ui';ctx.textAlign='center';g.chars.forEach((ch,i)=>{ctx.fillStyle='#14243b';ctx.fillText(ch,left+i*cell+15,23);ctx.fillText(ch,16,top+i*cell+20);for(let j=0;j<n;j++){const v=g.scores[size][i][j],x=left+j*cell,y=top+i*cell;ctx.fillStyle=rgb(v);ctx.fillRect(x,y,cell,cell);ctx.strokeStyle='#cbd5e1';ctx.lineWidth=.5;ctx.strokeRect(x,y,cell,cell);ctx.font='9px monospace';ctx.fillStyle=v>.65?'white':'#14243b';ctx.fillText(v.toFixed(2),x+15,y+19)}ctx.font='15px system-ui'});const a=+$('a').value,b=+$('b').value;ctx.strokeStyle='#f97316';ctx.lineWidth=3;ctx.strokeRect(left+b*cell+1,top+a*cell+1,cell-2,cell-2);ctx.strokeRect(left+a*cell+1,top+b*cell+1,cell-2,cell-2)}
function locate(e){const r=c.getBoundingClientRect();return [Math.floor((e.clientY-r.top-top)/cell),Math.floor((e.clientX-r.left-left)/cell)]}c.onmousemove=e=>{const[i,j]=locate(e);if(i>=0&&j>=0&&i<n&&j<n)$('hover').textContent=`${size}×${size} | ${g.chars[i]} / ${g.chars[j]} | cosine = ${g.scores[size][i][j].toFixed(10)}`};c.onclick=e=>{const[i,j]=locate(e);if(i>=0&&j>=0&&i<n&&j<n){$('a').value=i;$('b').value=j;compare()}};hmDraw.push(draw);draw()}}
function download(g,a,b,size,va,vb){const cols=256,cell=8,left=160,rows=size*size/cols,stride=Math.max(110,rows*cell+40),c=document.createElement('canvas');c.width=left+cols*cell+20;c.height=120+2*stride;const x=c.getContext('2d');x.fillStyle='white';x.fillRect(0,0,c.width,c.height);x.fillStyle='#14243b';x.font='20px system-ui';x.fillText(`${g.chars[a]} / ${g.chars[b]} | ${size}×${size} | cosine = ${g.scores[size][a][b].toFixed(10)}`,20,32);x.font='15px system-ui';x.fillText('C-order; 256 bits/row; black=1, white=0; red border=different bits',20,65);[va,vb].forEach((v,k)=>{const y=110+k*stride;x.fillStyle='#14243b';x.font='30px system-ui';x.fillText(g.chars[k?b:a],20,y+32);for(let py=0;py<size;py++)for(let px=0;px<size;px++){x.fillStyle=v[py*size+px]?'#111827':'white';x.fillRect(70+px*64/size,y+py*64/size,64/size+.1,64/size+.1)}for(let j=0;j<v.length;j++){const xx=left+(j%cols)*cell,yy=y+Math.floor(j/cols)*cell;x.fillStyle=v[j]?'#111827':'white';x.fillRect(xx,yy,cell,cell);x.strokeStyle=va[j]!==vb[j]?'#ef4444':'#aeb8c5';x.strokeRect(xx+.5,yy+.5,cell-1,cell-1)}});const link=document.createElement('a');link.download=`${$('group').value}_${g.chars[a]}_${g.chars[b]}_${size}.png`;link.href=c.toDataURL('image/png');link.click()}
function compare(){redraw=[];hmDraw.forEach(f=>f());$('pairs').replaceChildren();const key=$('group').value,g=DATA[key],a=+$('a').value,b=+$('b').value,cell=+$('cell').value;$('pairtitle').textContent=`Đối chiếu ${g.chars[a]} / ${g.chars[b]} · ${names[key]}`;
for(const size of [16,32,64,128]){const n=size*size,va=bits(g.vectors[size][a],n),vb=bits(g.vectors[size][b],n),both=va.reduce((s,v,i)=>s+(v&&vb[i]?1:0),0),diff=va.reduce((s,v,i)=>s+(v!==vb[i]?1:0),0),section=document.createElement('section');section.innerHTML=`<h2>${size}×${size} · cosine = ${g.scores[size][a][b].toFixed(10)}</h2><p class="stat">${n.toLocaleString()} bits · ${both} vị trí cùng nét (1/1) · ${diff} vị trí khác nhau</p><button>Tải PNG đối chiếu</button><div class="scroll"><div class="track"><canvas class="strip"></canvas></div></div>`;$('pairs').append(section);section.querySelector('button').onclick=()=>download(g,a,b,size,va,vb);const scroll=section.querySelector('.scroll'),track=section.querySelector('.track'),c=section.querySelector('canvas'),ctx=c.getContext('2d'),left=165,stride=80,top=30,h=200;track.style.width=(left+n*cell+20)+'px';track.style.height=h+'px';function draw(){const w=scroll.clientWidth,dpr=devicePixelRatio||1;c.style.width=w+'px';c.style.height=h+'px';c.width=w*dpr;c.height=h*dpr;ctx.setTransform(dpr,0,0,dpr,0,0);ctx.fillStyle='white';ctx.fillRect(0,0,w,h);const offset=scroll.scrollLeft,start=Math.max(0,Math.floor(offset/cell)),end=Math.min(n,Math.ceil((offset+w-left)/cell));ctx.font='11px monospace';ctx.fillStyle='#64748b';for(let j=start;j<end;j++)if(j%16===0)ctx.fillText(j,left+j*cell-offset,18);[va,vb].forEach((v,k)=>{const y=top+k*stride;for(let j=start;j<end;j++){const x=left+j*cell-offset;ctx.fillStyle=v[j]?'#111827':'white';ctx.fillRect(x,y,cell,cell);ctx.strokeStyle=va[j]!==vb[j]?'#ef4444':'#aeb8c5';ctx.strokeRect(x+.5,y+.5,cell-1,cell-1);if($('digits').checked){ctx.font=(cell<16?'9':'11')+'px monospace';ctx.fillStyle=v[j]?'white':'#66758a';ctx.fillText(v[j],x+cell/2-3.3,y+cell/2+4)}}ctx.fillStyle='#f1f5f9';ctx.fillRect(0,y-5,left,stride-5);ctx.fillStyle='#14243b';ctx.font='28px system-ui';ctx.fillText(g.chars[k?b:a],12,y+30);for(let py=0;py<size;py++)for(let px=0;px<size;px++){ctx.fillStyle=v[py*size+px]?'#111827':'white';ctx.fillRect(85+px*48/size,y+py*48/size,48/size+.1,48/size+.1)}})}scroll.onscroll=draw;c.onmousemove=e=>{const r=c.getBoundingClientRect(),x=e.clientX-r.left,y=e.clientY-r.top,k=Math.floor((y-top)/stride),j=Math.floor((x-left+scroll.scrollLeft)/cell);if(x>=left&&k>=0&&k<2&&j>=0&&j<n&&y-top-k*stride<cell)$('hover').textContent=`${size}×${size} | index ${j} | pixel (y=${Math.floor(j/size)},x=${j%size}) | ${g.chars[a]}=${va[j]}, ${g.chars[b]}=${vb[j]}`};redraw.push(draw);draw()}}
$('group').onchange=setup;for(const id of ['a','b','cell'])$(id).onchange=compare;$('digits').onchange=()=>redraw.forEach(f=>f());window.onresize=()=>redraw.forEach(f=>f());setup();
</script></html>'''


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',type=Path,default=Path('artifacts/unifont_vowel_binary_vectors'))
    parser.add_argument('--output',type=Path,default=Path('artifacts/unifont_vowel_cosine_similarity'))
    parser.add_argument('--update',action='store_true',help='Regenerate existing exports')
    args=parser.parse_args();out=args.output;out.mkdir(parents=True,exist_ok=args.update)
    for sub in ('matrices','pairs','data','heatmaps','comparisons'):(out/sub).mkdir(exist_ok=args.update)
    meta=json.loads((args.source/'metadata.json').read_text());data={};summary=[];allpairs=[];wide=[];hashes={}
    label_font=meta.get('label_font',meta['font'])
    for key,chars in meta['groups'].items():
        n=len(chars);matrices={};data[key]={'chars':chars,'vectors':{},'scores':{}}
        for size in SIZES:
            source=args.source/'data'/f'{key}_{size}.npz';hashes[source.name]=hashlib.sha256(source.read_bytes()).hexdigest()
            source_data=np.load(source);assert list(source_data['chars'])==chars
            flat=source_data['flattened'].astype(np.float64);bits=source_data['bitmaps']
            assert np.array_equal(flat,bits.reshape(n,-1)) and np.isin(flat,[0,1]).all()
            norms=np.linalg.norm(flat,axis=1);assert np.all(norms>0)
            cosine=np.clip((flat@flat.T)/np.outer(norms,norms),0,1)
            assert np.allclose(cosine,cosine.T,atol=1e-14) and np.allclose(np.diag(cosine),1,atol=1e-14)
            pairs=[]
            for i in range(n):
                for j in range(i+1,n):
                    independent=np.count_nonzero((flat[i]==1)&(flat[j]==1))/np.sqrt(np.count_nonzero(flat[i])*np.count_nonzero(flat[j]))
                    assert abs(float(cosine[i,j])-independent)<1e-14
                    pairs.append((i,j,float(cosine[i,j])))
                    allpairs.append([key,size,chars[i],f'U+{ord(chars[i]):04X}',chars[j],f'U+{ord(chars[j]):04X}',format(cosine[i,j],'.17g')])
            pairs.sort(key=lambda p:(-p[2],p[0],p[1]))
            write_csv(out/'pairs'/f'{key}_{size}.csv',[['char_a','codepoint_a','char_b','codepoint_b','cosine']]+[[chars[i],f'U+{ord(chars[i]):04X}',chars[j],f'U+{ord(chars[j]):04X}',format(v,'.17g')] for i,j,v in pairs])
            write_csv(out/'matrices'/f'{key}_{size}.csv',[['character']+chars]+[[c]+[format(v,'.17g') for v in cosine[i]] for i,c in enumerate(chars)])
            np.savez_compressed(out/'data'/f'{key}_{size}.npz',chars=np.array(chars),cosine=cosine,flattened=flat.astype('uint8'))
            matrices[size]=cosine;data[key]['scores'][size]=cosine.tolist();data[key]['vectors'][size]=[base64.b64encode(np.packbits(v.astype('uint8'),bitorder='big')).decode() for v in flat]
            values=np.array([p[2] for p in pairs]);i,j,score=pairs[0]
            summary.append([key,size,n,len(pairs),float(values.min()),float(values.mean()),float(np.median(values)),float(values.max()),chars[i],chars[j]])
            comparison_png(out/'comparisons'/f'{key}_{size}_highest_cosine.png',chars,bits,i,j,size,score,label_font)
        for i in range(n):
            for j in range(i+1,n):wide.append([key,chars[i],chars[j]]+[format(matrices[s][i,j],'.17g') for s in SIZES])
        if meta.get('glyph_source') == 'unifont':
            assert all(np.allclose(matrices[16],matrices[s],atol=1e-14,rtol=0) for s in SIZES)
        heatmaps(out/'heatmaps'/f'{key}.png',chars,matrices,key,label_font)
        print(key,f'{n*(n-1)//2} pairs × 4 resolutions',flush=True)
    assert len(allpairs)==3504 and len(wide)==876
    write_csv(out/'all_pairs.csv',[['group','resolution','char_a','codepoint_a','char_b','codepoint_b','cosine']]+allpairs)
    write_csv(out/'pairs_across_resolutions.csv',[['group','char_a','char_b']+[f'cosine_{s}' for s in SIZES]]+wide)
    write_csv(out/'summary.csv',[['group','resolution','characters','unique_pairs','min','mean','median','max','highest_char_a','highest_char_b']]+summary)
    source_description = meta.get('source_description','Nguồn: DejaVu Sans raster trực tiếp; không phải UniFont.')
    (out/'index.html').write_text(PAGE.replace('__DATA__',json.dumps(data,ensure_ascii=False,separators=(',',':'))).replace('__SOURCE_DESCRIPTION__',source_description),encoding='utf-8')
    (out/'metadata.json').write_text(json.dumps(dict(source=str(args.source),glyph_source=meta.get('glyph_source','dejavu'),source_description=source_description,source_npz_sha256=hashes,groups=meta['groups'],resolutions=SIZES,formula='dot(a,b)/(norm(a)*norm(b))',dtype='float64',flatten_order='C',unique_pairs_per_resolution=876,total_pair_resolution_comparisons=3504,diagonal_in_csv_matrices=True,diagonal_in_pairs=False,zero_vectors=0),ensure_ascii=False,indent=2)+'\n')
    readme = '''# Cosine similarity — các họ nguyên âm

Mở `index.html` offline. Chọn nhóm hoa/thường, bấm ô heatmap hoặc chọn hai
ký tự. Bản xem hiển thị bốn heatmap có chung thang màu 0–1 và đối chiếu
bitmap/flattened binary vector của cặp đã chọn ở đủ bốn độ phân giải.
Viền đỏ đánh dấu bit khác nhau. Nút tải PNG xuất ảnh cặp đang xem ở độ
phân giải tương ứng, ngắt dòng 256 bit, ô 8 px, giữ đủ phần tử.

Nguồn: `artifacts/vowel_binary_vectors/data`, 120 ký tự bao gồm chữ base.
Tính trên vector native V16/V32/V64/V128, C-order, ink=1, background=0,
trước Linear; không dịch chuyển, chuẩn hóa lại bitmap hay gộp các nhóm.
Cosine = dot(a,b)/(norm(a)*norm(b)), tính float64, không làm tròn trước tính.
Mọi vector đều khác zero. Với binary, kiểm tra độc lập từng cặp bằng
`số vị trí cùng 1 / sqrt(số bit 1 của a * số bit 1 của b)`.

8 nhóm tách hoa/thường. A/a và O/o có 18 ký tự mỗi nhóm (153 cặp), E/e
và U/u có 12 ký tự (66 cặp). Tổng 876 cặp không thứ tự, không tự so sánh,
mỗi độ phân giải; 3.504 kết quả trên bốn độ phân giải. Không so khác nhóm.

- `heatmaps/`: 8 PNG, mỗi ảnh chứa đủ bốn ma trận, nhãn ký tự, điểm 2 số lẻ.
- `comparisons/`: 32 PNG đối chiếu cặp có cosine cao nhất ở từng nhóm/độ
  phân giải. Các cặp khác có thể chọn và tải trực tiếp trong viewer.
- `matrices/`: 32 CSV ma trận đầy đủ, bao gồm đường chéo và hai phía đối xứng.
- `pairs/`: 32 CSV tất cả cặp khác nhau, sắp giảm dần cosine.
- `all_pairs.csv`: toàn bộ 3.504 kết quả, không bỏ cặp theo ngưỡng.
- `pairs_across_resolutions.csv`: 876 cặp, bốn cột cosine để đối chiếu.
- `summary.csv`: min/mean/median/max chỉ tính cặp khác ký tự.
- `data/`: NPZ lưu cosine float64, thứ tự ký tự và flattened uint8.
- `metadata.json`: định nghĩa, inventory và SHA256 của từng NPZ nguồn.

Heatmap làm tròn 2 số, viewer 10 số; CSV lưu tối đa 17 chữ số có nghĩa.
Độ tương tự raster chịu ảnh hưởng của font, hinting và cách căn glyph;
điểm cosine không phải độ chính xác nhận dạng hay chất lượng chữ sinh.

Tái tạo: `/opt/conda/bin/python scripts/visualize_vowel_cosine.py --output artifacts/vowel_cosine_similarity_new`
'''
    if meta.get('glyph_source') == 'unifont':
        readme = readme.replace('artifacts/vowel_binary_vectors/data','artifacts/unifont_vowel_binary_vectors/data')
        readme = readme.replace('Tính trên vector native V16/V32/V64/V128, C-order, ink=1, background=0,','Tính trên UniFont 16×16 gốc và nearest-repeat lên 32/64/128; C-order, ink=1, background=0,')
        readme = readme.replace('Độ tương tự raster chịu ảnh hưởng của font, hinting và cách căn glyph;','Cả bốn ma trận cosine bằng nhau (đã kiểm tra): repeat pixel không thêm chi tiết.\nBitmap gốc được giữ nguyên, không raster lại, không hinting/threshold thêm;')
        readme = readme.replace('artifacts/vowel_cosine_similarity_new','artifacts/unifont_vowel_cosine_similarity_new')
    (out/'README.md').write_text(readme,encoding='utf-8')
    print(f'Saved {len(allpairs)} cosine scores to {out}',flush=True)


if __name__=='__main__':main()
