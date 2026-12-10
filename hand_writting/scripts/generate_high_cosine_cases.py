"""Generate paired character/word diagnostics from the recommended pre-CNN model."""
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import html
import json
import os
from pathlib import Path
import re
import sys
import time
import unicodedata as ud

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'VATr-pp'))
from visualize_vowel_cosine import comparison_png

# Every preferred context must still occur in the corpus and pass exclusions.
PREFERRED_CONTEXTS = {
    ('à','ậ'): ['nhàn','bàn'], ('ê','ệ'): ['chuyên','viên'],
    ('è','ê'): ['thèm','chè'], ('é','ệ'): ['lé','vét'],
    ('ô','ộ'): ['đôi','đô'], ('ớ','ợ'): ['tướng','lướt'],
    ('u','ú'): ['chung','thu'], ('ẳ','ẵ'): ['lẳng','nhẳng'],
    ('ử','ữ'): ['nửa','cử'], ('è','ẹ'): ['trèo','vèo'],
    ('é','ẹ'): ['bé','lé'], ('ẹ','ê'): ['nhẹ','bẹ'],
    ('ẻ','ẹ'): ['bẻ','lẻ'], ('ó','ọ'): ['hóa','bó'],
    ('e','é'): ['me','be'], ('e','ẻ'): ['tre','ve'],
}


def digest(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def contexts_for(a,b,words,excluded):
    lower_a,lower_b=a.lower(),b.lower()
    candidates={}
    for word,count in words.items():
        if not 2 <= len(word) <= 10 or word in excluded:continue
        for k,c in enumerate(word):
            if c != lower_a:continue
            other=word[:k]+lower_b+word[k+1:]
            if other not in words or other in excluded:continue
            wa,wb=(word.upper(),other.upper()) if a.isupper() else (word,other)
            frame=word[:k]+'{glyph}'+word[k+1:]
            candidates[frame]=(min(count,words[other]),count+words[other],wa,wb,k,count,words[other])
    preferred=PREFERRED_CONTEXTS.get((lower_a,lower_b),[])
    ranked=sorted(candidates.values(),key=lambda x:(preferred.index(x[2].lower()) if x[2].lower() in preferred else len(preferred),-x[0],-x[1],len(x[2]),x[2]))
    chosen=[];used=set()
    for _,_,wa,wb,k,fa,fb in ranked:
        if wa in used or wb in used:continue
        assert len(wa)==len(wb) and [(i,x,y) for i,(x,y) in enumerate(zip(wa,wb)) if x!=y]==[(k,a,b)]
        chosen.append(dict(a=wa,b=wb,target_index=k,corpus_count_a=fa,corpus_count_b=fb))
        used.update((wa,wb))
        if len(chosen)==2:return chosen
    raise ValueError(f'Fewer than two distinct observed word contexts for {a}/{b}')


def highlight(draw,xy,text,target_index,font):
    x,y=xy
    for i,c in enumerate(text):
        draw.text((x,y),c,font=font,fill='#c2410c' if i==target_index else '#14243b')
        x+=draw.textlength(c,font=font)


def projection_block(draw,top,width,case,projection,font_path):
    font=ImageFont.truetype(font_path,21);small=ImageFont.truetype(font_path,16)
    a,b=projection['vectors'][case['a']],projection['vectors'][case['b']]
    raw=case['cosine_by_resolution']['16'];score=case['embedding_cosine']
    draw.rectangle((10,top,width-10,top+248),fill='white',outline='#cbd5e1')
    draw.text((20,top+10),f'Cosine trước Linear: {raw:.10f}     →     Cosine sau Linear (W·x + b): {score:.10f}     |     Δ = {score-raw:+.10f}',font=font,fill='#14243b')
    draw.text((20,top+43),f'Embedding {len(a)} chiều · trước positional encoding/decoder · màu liên tục: cam âm, trắng 0, xanh dương · cùng thang ±{projection["max_abs"]:.5f}',font=small,fill='#475569')
    left=190;cell=max(1,(width-left-25)//len(a))
    for k,(char,vector) in enumerate(((case['a'],a),(case['b'],b))):
        y=top+80+k*50
        draw.text((20,y-5),f'{char} → embedding',font=small,fill='#14243b')
        for j,value in enumerate(vector):
            amount=min(1,abs(float(value))/projection['max_abs'])
            target=np.array([37,99,235]) if value>=0 else np.array([234,88,12])
            color=tuple(np.rint(255+(target-255)*amount).astype(int))
            x=left+j*cell;draw.rectangle((x,y,x+cell-1,y+cell-1),fill=color)
        draw.text((left,y+cell+5),f'index 0 → {len(a)-1} · norm={np.linalg.norm(vector.astype(float)):.6f}',font=small,fill='#64748b')
    # A common [-1,1] scale makes the two cosine scores directly comparable.
    for k,(label,value,color) in enumerate((('Trước',raw,'#64748b'),('Sau',score,'#2563eb'))):
        x=190+k*900;y=top+200;length=600;zero=x+length//2
        draw.text((x-85,y-8),label,font=small,fill='#14243b')
        draw.line((x,y+5,x+length,y+5),fill='#cbd5e1',width=6)
        end=x+round((value+1)*length/2)
        draw.line((zero,y+5,end,y+5),fill=color,width=10)
        draw.line((zero,y-4,zero,y+15),fill='#14243b')
        draw.text((x,y+14),'-1',font=small,fill='#64748b');draw.text((zero,y+14),'0',font=small,fill='#64748b');draw.text((x+length-15,y+14),'1',font=small,fill='#64748b')


def panel(path,vector_image,case,images,font_path,writer,step,projection=None):
    header=Image.open(vector_image).convert('RGB')
    extra=260 if projection is not None else 0
    width=header.width;height=header.height+410+extra
    output=Image.new('RGB',(width,height),'#f2f5fa');output.paste(header,(0,0))
    draw=ImageDraw.Draw(output);font=ImageFont.truetype(font_path,20);small=ImageFont.truetype(font_path,16)
    if projection is not None:projection_block(draw,header.height+5,width,case,projection,font_path)
    y=header.height+9+extra
    draw.text((20,y),f'Checkpoint component {step} · UniFont 16×16 + Linear · fixed style writer {writer} · generated height 32 px, display ×3',font=font,fill='#14243b')
    draw.text((20,y+33),'Cosine 16 / 32 / 64 / 128 = '+ ' / '.join(f'{v:.8f}' for v in case['cosine_by_resolution'].values()),font=small,fill='#475569')
    samples=[dict(a=case['a'],b=case['b'],target_index=0)]+case['contexts']
    cell=(width-40)//3
    for k,sample in enumerate(samples):
        x=20+k*cell;yy=y+72
        draw.rectangle((x,yy,x+cell-12,height-16),fill='white',outline='#cbd5e1')
        draw.text((x+12,yy+8),['Ký tự đứng riêng','Ngữ cảnh từ 1','Ngữ cảnh từ 2'][k],font=font,fill='#14243b')
        for side,word in enumerate((sample['a'],sample['b'])):
            row_y=yy+43+side*130
            highlight(draw,(x+12,row_y),word,sample['target_index'],font)
            raw=images[word];scaled=raw.resize((raw.width*3,96),Image.Resampling.NEAREST)
            assert scaled.width <= cell-30
            output.paste(scaled.convert('RGB'),(x+12,row_y+28))
    output.save(path)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,default=ROOT/'artifacts/unifont_high_cosine_generation')
    p.add_argument('--checkpoint',type=Path,default=ROOT/'VATr-pp/runs/weights_upload_261114/component_176500_generator.pth')
    p.add_argument('--device',default='cuda')
    p.add_argument('--update',action='store_true',help='Regenerate this report in place')
    args=p.parse_args();out=args.output.resolve();out.mkdir(parents=True,exist_ok=args.update)
    for sub in ('pairs','vectors','samples','heatmaps'):(out/sub).mkdir(exist_ok=args.update)
    started=time.time();reference_root=ROOT/'VATr-pp/runs/pretrained_longtail_v1/component'
    references=json.loads((reference_root/'benchmark_references.json').read_text())
    excluded={r['text'].lower() for style in references['styles'] for r in style['references']}
    corpus=ROOT/'VATr-pp/files/vietnamese/corpus.txt'
    words=Counter(ud.normalize('NFC',w) for w in re.findall(r'[^\W\d_]+',corpus.read_text().lower()))
    cosine_root=ROOT/'artifacts/unifont_vowel_cosine_similarity'
    with (cosine_root/'pairs_across_resolutions.csv').open(encoding='utf-8-sig') as f:
        cases=[r for r in csv.DictReader(f) if float(r['cosine_16'])>.9]
    cases.sort(key=lambda r:(r['group'],-float(r['cosine_16']),r['char_a'],r['char_b']))
    records=[];prompts=set()
    for row in cases:
        a,b=row['char_a'],row['char_b'];contexts=contexts_for(a,b,words,excluded)
        record=dict(id=f'{row["group"]}_U{ord(a):04X}_U{ord(b):04X}',group=row['group'],a=a,b=b,
                    cosine_by_resolution={str(s):float(row[f'cosine_{s}']) for s in (16,32,64,128)},contexts=contexts)
        records.append(record);prompts.update((a,b))
        for c in contexts:prompts.update((c['a'],c['b']))
    assert len(records)==120
    (out/'cases.json').write_text(json.dumps(records,ensure_ascii=False,indent=2)+'\n')
    print(f'Prepared {len(records)} pairs, {len(prompts)} unique prompts, two observed minimal word pairs each.',flush=True)

    import torch
    from data.vietnamese import load_manifest,to_tensor
    from models.model import Generator
    from models.OCR_network import strLabelConverter
    from train_vietnamese import model_args,seed_all
    os.chdir(ROOT/'VATr-pp');torch.set_num_threads(4);seed_all(742)
    if args.device.startswith('cuda'):torch.cuda.set_per_process_memory_fraction(.08)
    state=torch.load(args.checkpoint,map_location='cpu',weights_only=False)
    manifest=load_manifest(Path(state['config']['manifest']),verify_sources=False)
    assert state['step']==176500 and state['alphabet']==manifest['alphabet']
    assert state['model']['G']['query_embed.linear.weight'].shape[1]==256
    assert not any('query_embed.encoder.' in key for key in state['model']['G'])
    cfg=model_args(manifest,args.device,not state['config']['legacy_generator_layout'])
    cfg.correct_style_layout=not state['config']['legacy_generator_layout']
    model=Generator(cfg).to(args.device).eval();model.load_state_dict(state['model']['G'],strict=True)
    assert model.query_embed.projection_type=='linear' and model.query_embed.symbols_repr.shape[1]==256
    converter=strLabelConverter(state['alphabet'])
    for word in prompts:converter.encode([word])
    # One writer and exactly the same 15 saved reference images for all prompts.
    style=references['styles'][0];writer=style['writer'];n=state['config']['num_examples']
    assert len(style['references'])==n
    assert not set(prompts)&{r['text'] for r in style['references']}
    sheet=Image.open(reference_root/'benchmark_references.png').convert('L')
    reference_page=Image.new('L',(192,n*36),255);tensors=[]
    for i in range(n):
        tile=sheet.crop((0,i*36,192,i*36+32));tensors.append(to_tensor(tile)[0]);reference_page.paste(tile,(0,i*36))
    reference_page.save(out/'style_references.png')
    style_tensor=torch.stack(tensors).unsqueeze(0).to(args.device)
    images={};image_files={};image_hashes={}
    with torch.inference_mode():
        memory=model.compute_style(style_tensor)
        for i,word in enumerate(sorted(prompts,key=lambda x:(len(x),x))):
            query,_,_=converter.encode([word]);fake=model.generate(memory,query.to(args.device))
            assert fake.shape[-2:]==(32,16*len(word))
            pixels=((fake[0,0].clamp(-1,1).cpu().numpy()+1)*127.5).astype('uint8')
            image=Image.fromarray(pixels);filename='samples/'+hashlib.sha256(word.encode()).hexdigest()[:20]+'.png'
            image.save(out/filename);images[word]=image;image_files[word]=filename;image_hashes[word]=digest(out/filename)
            if (i+1)%50==0:print(f'Generated {i+1}/{len(prompts)} unique prompts',flush=True)
    font_path=ROOT/'artifacts/unifont_vowel_binary_vectors/metadata.json'
    vector_meta=json.loads(font_path.read_text());font_path=vector_meta['label_font']
    for record in records:
        native=np.load(ROOT/f'artifacts/unifont_vowel_binary_vectors/data/{record["group"]}_16.npz')
        chars=list(native['chars']);i,j=chars.index(record['a']),chars.index(record['b'])
        vector_path=out/'vectors'/f'{record["id"]}.png'
        comparison_png(vector_path,chars,native['bitmaps'],i,j,16,record['cosine_by_resolution']['16'],font_path)
        panel(out/'pairs'/f'{record["id"]}.png',vector_path,record,images,font_path,writer,state['step'])
        record['panel']='pairs/'+record['id']+'.png'
        record['samples']=[dict(context=k,a=sample['a'],b=sample['b'],file_a=image_files[sample['a']],file_b=image_files[sample['b']]) for k,sample in enumerate([dict(a=record['a'],b=record['b'])]+record['contexts'])]
    for key in vector_meta['groups']:
        (out/'heatmaps'/f'{key}.png').write_bytes((cosine_root/'heatmaps'/f'{key}.png').read_bytes())
    (out/'cases.json').write_text(json.dumps(records,ensure_ascii=False,indent=2)+'\n')
    metadata=dict(checkpoint=str(args.checkpoint),checkpoint_sha256=digest(args.checkpoint),step=state['step'],glyph_encoder='linear',glyph_native_size=16,
                  checkpoint_selection='Recommended pre-CNN component 176500: expanded supervisor CER 12.6901%, exact 65%; subsequent continuation and content/HAT pilot did not pass improvement gates.',
                  writer=writer,style_references=style['references'],style_source=str(reference_root),style_tensor_sha256=hashlib.sha256(style_tensor.cpu().numpy().tobytes()).hexdigest(),
                  reference_sheet_sha256=digest(reference_root/'benchmark_references.png'),seed=742,style_memory_computed_once=True,eval_mode=True,add_noise=cfg.add_noise,
                  threshold='cosine > 0.9, strictly; native UniFont flattened vectors',pairs=len(records),sample_slots=6*len(records),unique_prompts=len(prompts),
                  corpus=str(corpus),corpus_sha256=digest(corpus),contexts='Two distinct observed corpus word pairs; exact one-character substitution. Corpus counts are occurrence counts, not lexicographic validation.',
                  generated_samples={word:dict(file=image_files[word],sha256=image_hashes[word]) for word in sorted(prompts)},elapsed_seconds=time.time()-started,
                  torch=torch.__version__,device=args.device,correct_style_layout=cfg.correct_style_layout,query_position=cfg.query_position)
    (out/'metadata.json').write_text(json.dumps(metadata,ensure_ascii=False,indent=2)+'\n')
    with (out/'cases.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f);w.writerow(['group','char_a','char_b','cosine','word1_a','word1_b','word2_a','word2_b','panel'])
        for r in records:w.writerow([r['group'],r['a'],r['b'],format(r['cosine_by_resolution']['16'],'.17g'),r['contexts'][0]['a'],r['contexts'][0]['b'],r['contexts'][1]['a'],r['contexts'][1]['b'],r['panel']])
    cards=[]
    for r in records:
        a,b=html.escape(r['a']),html.escape(r['b']);words_text=' · '.join(html.escape(c['a']+' / '+c['b']) for c in r['contexts'])
        cards.append(f'<article data-group="{r["group"]}"><h2>{a} / {b} · cosine {r["cosine_by_resolution"]["16"]:.8f}</h2><p>{r["group"]} · {words_text} · <a href="{r["panel"]}">Mở PNG đầy đủ</a></p><a href="{r["panel"]}"><img loading="lazy" src="{r["panel"]}" alt="Đối chiếu {a} và {b}"></a></article>')
    options=''.join(f'<option>{key}</option>' for key in vector_meta['groups'])
    page='''<!doctype html><html lang="vi"><meta charset="utf-8"><title>High-cosine UniFont · generated handwriting</title><style>body{font:16px system-ui;margin:24px;background:#f2f5fa;color:#14243b}p{line-height:1.6}h1{font-size:26px}h2{font-size:20px}article{background:white;border:1px solid #cbd5e1;border-radius:8px;padding:16px;margin:24px 0}article img{width:100%;height:auto}header{position:sticky;top:0;background:#f2f5fa;padding:12px;z-index:2}select{font:inherit}a{color:#2257b2}</style><h1>UniFont cosine &gt; 0,9 · mẫu sinh từ checkpoint trước CNN</h1>'''
    page+=f'<p><b>120 cặp · checkpoint component 176.500 · style cố định writer {writer}.</b> Mỗi cặp: vector nhị phân đối chiếu, glyph nguồn, và sáu ảnh sinh (hai ký tự đơn, hai cặp từ). Trong mỗi ngữ cảnh chỉ đổi đúng một ký tự; vị trí cần đánh giá được tô màu cam ở nhãn.</p>'
    page+='<p>UniFont 16×16 gốc + Linear, giữ đúng cấu hình checkpoint; không fine-tune. Cosine bằng nhau ở 16/32/64/128 vì các cỡ lớn lặp pixel. Mẫu sinh chỉ chạy một lần từ đầu vào gốc 16×16. Ảnh sinh native cao 32 px, phóng nearest-neighbor ×3 khi xem; không sửa nét hay dấu.</p>'
    page+='<p>Hai cặp từ được chọn trước inference từ corpus và chỉ thay đúng một codepoint, không trùng transcript của style references. Chúng có mặt trong corpus nhưng có thể gồm từ hiếm hoặc lỗi nhãn. Cùng prompt được sinh một lần và tái sử dụng giữa các cặp; không chọn lại mẫu theo chất lượng.</p>'
    page+='<p><a href="style_references.png">15 ảnh style cố định</a> · <a href="cases.csv">Danh sách cặp và từ CSV</a> · <a href="metadata.json">Checkpoint, seed và provenance</a> · <a href="cases.json">Toàn bộ sample paths</a></p>'
    page+='<header>Lọc nhóm <select id="group"><option value="all">Tất cả (120 cặp)</option>'+options+'</select><span id="count"></span></header>'+''.join(cards)
    page+='''<script>document.getElementById('group').onchange=function(){let n=0;document.querySelectorAll('article').forEach(a=>{a.hidden=this.value!=='all'&&a.dataset.group!==this.value;if(!a.hidden)n++});document.getElementById('count').textContent=' · '+n+' cặp'};</script></html>'''
    (out/'index.html').write_text(page,encoding='utf-8')
    (out/'README.md').write_text(f'''# Chẩn đoán sinh chữ trên các cặp UniFont cosine > 0,9

Mở `index.html`: 120 cặp, lọc theo 8 nhóm. Mỗi PNG trong `pairs/` gồm đối
chiếu flattened vector 16×16 và sáu sample: a/b đứng riêng, word1_a/b,
word2_a/b. Các cỡ phóng UniFont cho cosine bằng nhau; không sinh lại theo
cỡ phóng vì checkpoint sử dụng đúng 256 chiều đầu vào gốc.

Checkpoint `{args.checkpoint}`: component 176.500, trước glyph CNN, Linear.
Chọn theo báo cáo 250k và pilot content/HAT: nguồn CER 12,6901%, exact 65%;
continuation không cải thiện ổn định. Các chỉ số chọn nguồn là supervisor
proxy có sẵn, không phải chấm người trên bộ cặp mới này.

Style: writer {writer}, 15 reference crop nguyên bản đã lưu, một memory
style dùng lại cho mọi prompt. Seed 742; eval, no-grad, add_noise=False;
giữ legacy layout và query_position đúng checkpoint. Không chỉnh bitmap,
projection, trọng số hay ảnh handwriting. Ảnh raw cao 32 px ở `samples/`;
panel chỉ phóng nearest-neighbor ×3. Không chạy OCR/chọn lọc output.

Mọi cặp có cosine >0,9 (strict); 120 cặp × 6 = 720 vị trí sample, {len(prompts)}
prompt độc nhất được sinh một lần và dùng lại để giữ cùng output giữa các cặp.
Hai ngữ cảnh từ khác nhau lấy từ corpus, mỗi cặp từ chỉ khác một ký tự.
Tần suất corpus và vị trí thay thế ở `cases.json`; corpus không thay thế từ điển
chuẩn, có thể chứa từ hiếm/lỗi nhãn. Không prompt nào trùng transcript reference.

`metadata.json` lưu checkpoint SHA256, cấu hình, seed, reference labels/hash,
hash corpus và hash mọi ảnh raw. `vectors/` lưu ảnh đối chiếu riêng;
`heatmaps/` giữ đủ bốn ma trận mỗi nhóm; `cases.csv` là bảng tra toàn bộ cặp.

Tái tạo từ repo root (output mới):
`PYTHONPATH=/tmp/vatrpp-glyph-deps:VATr-pp /opt/conda/bin/python scripts/generate_high_cosine_cases.py --output artifacts/unifont_high_cosine_generation_new`
''',encoding='utf-8')
    print(f'Completed {len(records)} paired panels in {time.time()-started:.1f}s: {out}',flush=True)


if __name__=='__main__':main()
