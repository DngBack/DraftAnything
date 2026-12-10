"""Evaluate the authors' original VATr++ checkpoint on 52 English letters and word contexts across 10 diverse styles.

Run from any directory with .venv-infer/bin/python. No training or weight changes.
Only allowlisted data classes may be deserialized from the two legacy datasets.
"""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import pickle
import random
import string
import subprocess
import sys
import time

import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch
import torchvision.models as tv_models

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / 'outputs/upstream_english_source'
AUTHOR_URL = 'https://drive.google.com/file/d/1MKUKzhjLRiyOVjJSh51KzYpPkKXR8zWo/view'
DATA_URL = 'https://drive.google.com/file/d/1oH3MesrS377IxEwLj2hxXHRqNJcbZb1H/view'
ALLOWED = {
    ('PIL.Image', 'Image'): Image.Image,
    ('numpy.core.multiarray', '_reconstruct'): np._core.multiarray._reconstruct,
    ('numpy', 'ndarray'): np.ndarray,
    ('numpy', 'dtype'): np.dtype,
}


class DataOnlyUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if (module, name) not in ALLOWED:
            raise pickle.UnpicklingError(f'Disallowed global: {module}.{name}')
        return ALLOWED[module, name]


def data_load(handle, **kwargs):
    return DataOnlyUnpickler(handle, **kwargs).load()


def sha256(path):
    with Path(path).open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


def font(size):
    for p in ['/opt/conda/fonts/DejaVuSans.ttf', '/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf']:
        if Path(p).exists():
            return ImageFont.truetype(p, size)
    return ImageFont.load_default(size=size)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, default=ROOT/'outputs/original_english_diverse_context')
    p.add_argument('--device', default='cuda')
    p.add_argument('--seed', type=int, default=742)
    args = p.parse_args()
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    (out/'samples').mkdir()
    (out/'references').mkdir()
    started = time.time()
    torch.set_num_threads(4)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if args.device.startswith('cuda'):
        torch.cuda.manual_seed_all(args.seed)
        torch.cuda.set_per_process_memory_fraction(0.05)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    checkpoint_path = ROOT/'files/pretrained/vatrpp_author_original.pth'
    dataset_path = ROOT/'files/pretrained/IAM-32-pa.pickle'
    glyph_path = ROOT.parent/'VATr/files/unifont.pickle'
    # Original source opens files/unifont.pickle relative to CWD.
    os.chdir(ROOT.parent/'VATr')
    sys.path.insert(0, str(SOURCE))
    from models.model import Generator
    from models.OCR_network import strLabelConverter
    from util.misc import add_vatr_args
    from data.dataset import get_transform
    cfg = add_vatr_args(argparse.ArgumentParser()).parse_args([])
    cfg.device = args.device
    assert cfg.add_noise is False
    assert not set(string.ascii_letters) - set(cfg.alphabet)
    state = torch.load(checkpoint_path, map_location='cpu', weights_only=True)
    weights = {k.removeprefix('netG.'):v for k,v in state['model'].items() if k.startswith('netG.')}
    # Skip redundant ImageNet download: all encoder tensors are loaded strictly below.
    original_resnet18 = tv_models.resnet18
    original_pickle_load = pickle.load
    tv_models.resnet18 = lambda *a, **kw: original_resnet18(*a, **{**kw, 'weights': None})
    pickle.load = data_load
    try:
        model = Generator(cfg)
    finally:
        tv_models.resnet18 = original_resnet18
        pickle.load = original_pickle_load
    result = model.load_state_dict(weights, strict=True)
    assert not result.missing_keys and not result.unexpected_keys
    model = model.to(args.device).eval()
    converter = strLabelConverter(cfg.alphabet + cfg.special_alphabet)
    with dataset_path.open('rb') as f:
        dataset = data_load(f)['test']
    letters = string.ascii_uppercase + string.ascii_lowercase
    word_lists = [
        'apple paper lake', 'book rabbit table', 'cat ocean music', 'dog garden field',
        'egg green tree', 'fish coffee leaf', 'goat tiger bag', 'house school path',
        'ink river taxi', 'jam enjoy major', 'kite pocket book', 'lamp yellow hill',
        'moon summer dream', 'nest window rain', 'orange stone zoo', 'pen apple sleep',
        'queen quiet equal', 'rain forest star', 'sun basket grass', 'tree water light',
        'umbrella music blue', 'vase river wave', 'water flower snow', 'xray extra fox',
        'yellow happy sky', 'zebra puzzle jazz',
    ]
    prompts = {}
    for i,c in enumerate(string.ascii_lowercase):
        prompts[c] = word_lists[i].split()
        prompts[c.upper()] = [w.upper() for w in prompts[c]]
    for c in letters:
        assert len(prompts[c])==3 and all(c in w for w in prompts[c])
    all_queries = set(letters) | {w for words in prompts.values() for w in words}
    assert all(not(set(q)-set(cfg.alphabet)) for q in all_queries)
    old=json.loads((ROOT/'outputs/original_english_alphabet/run.json').read_text())
    previous_writers={s['writer'] for s in old['styles']}
    # Select writer diversity using genuine references only, before generation.
    # Simple image descriptors are a coverage heuristic, not style ground truth.
    candidate_refs={}; descriptors={}
    def image_features(im,label):
        a=np.asarray(im.convert('L'),dtype=np.float32)/255
        ink=1-a;mask=ink>0.35
        y,x=np.where(mask)
        if len(x)<4:return None
        yy=y-y.mean();xx=x-x.mean()
        slope=float((xx*yy).mean()/(np.square(yy).mean()+1e-5))
        return [im.width/max(1,len(label)),float(ink.mean()),float(mask.mean()),float(y.std()),slope,float(np.abs(np.diff(a,axis=0)).mean()),float(np.abs(np.diff(a,axis=1)).mean())]
    for writer in sorted(dataset):
        if writer in previous_writers or writer=='None':continue
        available=[(i,x) for i,x in enumerate(dataset[writer]) if x['label'] not in all_queries]
        if len(available)<15:continue
        chosen=random.Random(f'{args.seed}:{writer}').sample(available,15)
        features=[image_features(x['img'],x['label']) for _,x in chosen]
        features=[f for f in features if f is not None]
        if len(features)<10:continue
        candidate_refs[writer]=chosen
        descriptors[writer]=np.median(features,axis=0)
    ids=sorted(descriptors)
    matrix=np.array([descriptors[w] for w in ids]);median=np.median(matrix,axis=0)
    scale=np.percentile(matrix,75,axis=0)-np.percentile(matrix,25,axis=0)
    z=np.clip((matrix-median)/np.maximum(scale,1e-6),-3,3)
    chosen_indices=[int(np.argmin(np.square(z).sum(1)))]
    while len(chosen_indices)<10:
        dist=np.min([np.square(z-z[j]).sum(1) for j in chosen_indices],axis=0)
        dist[chosen_indices]=-1
        chosen_indices.append(int(np.argmax(dist)))
    writers=[ids[i] for i in chosen_indices]
    print('Selected 10 new writers from',len(ids),'candidates:',writers,flush=True)
    transform=get_transform(grayscale=True);styles=[];records=[]
    with torch.inference_mode():
        for column,writer in enumerate(writers):
            references=[];tensors=[]
            for j,(idx,item) in enumerate(candidate_refs[writer]):
                im=item['img'].convert('L');assert im.height==32
                padded=Image.new('L',(192,32),255)
                padded.paste(im.crop((0,0,min(im.width,192),32)),(0,0))
                rel=f'references/writer_{writer}_{j:02d}.png';padded.save(out/rel)
                references.append(dict(dataset_index=idx,image_id=item.get('image_id'),text=item['label'],image=rel,sha256=sha256(out/rel)))
                tensors.append(transform(padded)[0])
            style=torch.stack(tensors).unsqueeze(0).to(args.device)
            memory=model.compute_style(style)
            styles.append(dict(sample=column+1,writer=writer,references=references,selection_descriptor=descriptors[writer].tolist()))
            cache={}
            for char in letters:
                for kind,text in [('single',char)]+[('word',w) for w in prompts[char]]:
                    if text not in cache:
                        q,_,_=converter.encode([text]);fake=model.generate(memory,q.to(args.device))
                        assert torch.isfinite(fake).all()
                        assert tuple(fake.shape)==(1,1,32,16*len(text))
                        a=((fake[0,0].cpu().numpy()+1)/2*255).astype(np.uint8)
                        rel=f'samples/{text}_style{column+1:02d}_writer{writer}.png'
                        Image.fromarray(a).save(out/rel);cache[text]=rel
                    rel=cache[text]
                    records.append(dict(character=char,codepoint=f'U+{ord(char):04X}',case='upper' if char.isupper() else 'lower',kind=kind,text=text,sample=column+1,writer=writer,image=rel,sha256=sha256(out/rel),width=16*len(text),height=32))
            print(f'Generated style {column+1}/10, writer {writer}: {len(cache)} unique queries',flush=True)
    lookup={(r['character'],r['sample'],r['text']):r for r in records}
    pages=[];page_files=[];context_files={}
    def header(title,subtitle):
        im=Image.new('RGB',(1600,2000),'white');d=ImageDraw.Draw(im)
        d.text((40,30),title,font=font(32),fill='#172238')
        d.text((40,85),subtitle,font=font(21),fill='#536174')
        return im,d
    for offset in range(0,52,13):
        chars=letters[offset:offset+13]
        im,d=header(f'VATr++ | Isolated letters {chars[0]} - {chars[-1]} | 10 new styles','Original author checkpoint; fixed 15 references per writer; native 16 x 32 px, shown 3x')
        for j,writer in enumerate(writers):
            d.text((145+j*142,145),f'S{j+1:02d}',font=font(20),fill='black')
            d.text((145+j*142,175),f'w{writer}',font=font(18),fill='#536174')
        for row,c in enumerate(chars):
            y=235+row*125
            if row%2==0:d.rectangle((30,y-5,1560,y+113),fill='#f4f6fa')
            d.text((55,y+27),c,font=font(30),fill='black')
            for j in range(10):
                raw=Image.open(out/lookup[c,j+1,c]['image'])
                im.paste(raw.resize((48,96),Image.Resampling.NEAREST),(160+j*142,y))
        name=f'isolated_{chars[0]}-{chars[-1]}.png';im.save(out/name);pages.append(im);page_files.append(name)
    overview=Image.new('RGB',(3200,4000),'white')
    for i,im in enumerate(pages):overview.paste(im,((i%2)*1600,(i//2)*2000))
    overview.save(out/'contact_sheet_52_letters_10_styles.png')
    # One page per target character, showing the same 10 writers in all four columns.
    for c in letters:
        im,d=header(f'VATr++ | Target {c} | Isolated character and 3 word contexts','Same original checkpoint and same support across columns; all outputs generated as complete queries')
        texts=[c]+prompts[c];xs=[220,410,790,1170]
        d.text((40,150),'Style / writer',font=font(22),fill='black')
        for x,t in zip(xs,texts):d.text((x,150),t,font=font(26),fill='#172238')
        for row,writer in enumerate(writers):
            y=230+row*165
            if row%2==0:d.rectangle((30,y-10,1570,y+145),fill='#f4f6fa')
            d.text((45,y+24),f'S{row+1:02d} / {writer}',font=font(24),fill='black')
            for x,t in zip(xs,texts):
                raw=Image.open(out/lookup[c,row+1,t]['image'])
                im.paste(raw.resize((raw.width*2,64),Image.Resampling.NEAREST),(x,y+22))
        d.text((40,1920),'Native height 32 px, displayed 2x; no retouching. Uppercase targets use ALL-CAPS words.',font=font(21),fill='#536174')
        name=f'context_U{ord(c):04X}_{c}.png';im.save(out/name)
        pages.append(im);page_files.append(name);context_files[c]=name
    for start in (0,5):
        im,d=header(f'VATr++ | Genuine style references S{start+1:02d}-S{start+5:02d}','15 fixed word images per writer; exact target words excluded from supports (case-sensitive)')
        for col,style in enumerate(styles[start:start+5]):
            x=40+col*310
            d.text((x,150),f'S{start+col+1:02d} / writer {style["writer"]}',font=font(21),fill='black')
            for row,r in enumerate(style['references']):
                y=220+row*110
                d.text((x,y),r['text'][:24],font=font(19),fill='#536174')
                im.paste(Image.open(out/r['image']).resize((288,48),Image.Resampling.NEAREST),(x,y+32))
        name=f'references_styles_{start+1:02d}-{start+5:02d}.png';im.save(out/name);pages.append(im);page_files.append(name)
    pdf='VATrpp_original_10_styles_letters_and_words.pdf'
    pages[0].save(out/pdf,save_all=True,append_images=pages[1:],resolution=170,quality=97,subsampling=0,title='VATr++ original - 10 styles - 52 letters with word contexts')
    meta=dict(checkpoint=str(checkpoint_path),checkpoint_url=AUTHOR_URL,checkpoint_sha256=sha256(checkpoint_path),checkpoint_epoch=state.get('epoch'),strict_load=True,generator_tensors=len(weights),source_repository='https://github.com/EDM-Research/VATr-pp',source_revision=subprocess.check_output(['git','-C',str(SOURCE),'rev-parse','HEAD'],text=True).strip(),dataset_url=DATA_URL,dataset_sha256=sha256(dataset_path),dataset_split='test',glyph_sha256=sha256(glyph_path),seed=args.seed,add_noise=False,precision='FP32',torch=torch.__version__,torchvision=__import__('torchvision').__version__,style_layout='original upstream',styles=styles,previous_writers_excluded=sorted(previous_writers),selection=dict(candidates=len(ids),method='Farthest-point coverage of robust-scaled reference-only image descriptors; seed writer nearest population median; no generated outputs used for selection.',descriptor_fields=['width_per_transcript_character','mean_ink','foreground_fraction','foreground_y_std','x_on_y_slope','vertical_pixel_difference','horizontal_pixel_difference'],caveat='Reference-image diversity proxy; not a guarantee of perceptual style separation.'),prompts=prompts,records=records,total_records=len(records),unique_pngs=len({r['image'] for r in records}),isolated_records=sum(r['kind']=='single' for r in records),word_records=sum(r['kind']=='word' for r in records),pdf_pages=len(pages),page_files=page_files,elapsed_seconds=round(time.time()-started,2))
    (out/'run.json').write_text(json.dumps(meta,ensure_ascii=False,indent=2,default=str))
    with (out/'samples.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(records[0]));w.writeheader();w.writerows(records)
    import html
    cards='\n'.join(f'<article><h2>{html.escape(c)} — {", ".join(prompts[c])}</h2><a href="{context_files[c]}"><img loading="lazy" src="{context_files[c]}" alt="{c}"></a></article>' for c in letters)
    (out/'index.html').write_text('<!doctype html><meta charset="utf-8"><title>VATr++ 10 styles · letters and words</title><style>body{font:18px system-ui;margin:30px;background:#eef1f5}article{background:white;margin:24px 0;padding:16px}img{width:100%;max-width:1200px}a{color:#215aac}</style><h1>VATr++ gốc · 10 style mới</h1><p>52 ký tự; mỗi ký tự có chữ đơn và 3 từ chứa đúng ký tự đó. 10 writer test IAM, cùng support giữa các prompt.</p><p><a href="'+pdf+'">PDF 58 trang</a> · <a href="contact_sheet_52_letters_10_styles.png">Contact sheet chữ đơn</a> · <a href="run.json">Thông số và provenance</a></p>'+cards)
    (out/'README_VI.md').write_text(f'''# VATr++ gốc: 10 style mới và ngữ cảnh từ

- [PDF {len(pages)} trang]({pdf}): 4 trang tổng quan chữ đơn, 52 trang ngữ cảnh theo ký tự, 2 trang support.
- [Gallery HTML](index.html): xem lần lượt từng ký tự và ba từ.
- [Contact sheet 52 chữ × 10 style](contact_sheet_52_letters_10_styles.png).
- [Metadata, prompts, SHA-256](run.json); [CSV](samples.csv).

52 chữ × 10 writer × (1 chữ đơn + 3 từ) = {len(records)} bản ghi: {meta['isolated_records']} chữ đơn và {meta['word_records']} ảnh từ. Một số từ phục vụ nhiều ký tự nên dùng lại ảnh inference đúng cùng prompt/support; tổng {meta['unique_pngs']} PNG sinh riêng biệt. Không ghép từ từ các ảnh chữ đơn: mỗi từ được generator sinh nguyên từ trong một query.

Dùng checkpoint gốc tác giả epoch {state.get('epoch')}, SHA-256 `{meta['checkpoint_sha256']}`, strict load {len(weights)} tensor; không fine-tune. Cấu hình gốc, FP32 eval, không thêm noise, 15 support cố định/writer. Tất cả các writer mới: {', '.join(writers)}; loại 5 writer ở lần trước.

Để mở rộng nét chữ, chọn 10 writer bằng farthest-point trên descriptor của ảnh tham chiếu thật (độ đậm, mật độ nét, độ nghiêng gần đúng, rộng/chữ, biến thiên pixel). Chọn trước khi sinh, không chọn kết quả đẹp. Đây là heuristic phủ đa dạng ảnh đầu vào, không đảm bảo mô hình tái tạo được 10 style khác biệt. Chi tiết descriptor và danh sách toàn bộ support trong run.json.

Mỗi ký tự có 3 từ tiếng Anh chứa đúng ký tự (phân biệt hoa/thường). Chữ hoa dùng từ ALL-CAPS để dễ so sánh và kiểm tra trường hợp nhiều hoa liền nhau; chữ thường dùng từ lowercase. Các exact prompt chữ/từ bị loại khỏi support trước khi chọn; support vẫn có thể chứa từng chữ mục tiêu. Test split lấy theo dữ liệu IAM phát hành, chưa kiểm chứng độc lập lịch sử huấn luyện checkpoint.

PNG gốc cao 32 px, rộng 16 × số ký tự; panel ngữ cảnh phóng 2× và tổng quan chữ đơn 3× nearest-neighbor. Không sửa nét, crop hay làm nét đầu ra. Đây là đánh giá trực quan, chưa có accuracy/CER độc lập. Môi trường torch {torch.__version__}, không khẳng định bit-for-bit với runtime bài báo.

Tái lập: `.venv-infer/bin/python scripts/evaluate_original_english_context.py --output /path/to/new_output` từ VATr-pp.
''')
    print(json.dumps({k:meta[k] for k in ['total_records','unique_pngs','isolated_records','word_records','pdf_pages','elapsed_seconds']}),flush=True)


if __name__=='__main__':main()
