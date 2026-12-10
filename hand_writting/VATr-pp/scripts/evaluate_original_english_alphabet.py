"""Evaluate the authors' original VATr++ checkpoint on 52 isolated English letters.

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
    p.add_argument('--output', type=Path, default=ROOT/'outputs/original_english_alphabet')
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
    rng = random.Random(args.seed)
    eligible = sorted(k for k,v in dataset.items() if k != 'None' and len(v) >= 15)
    writers = rng.sample(eligible, 5)
    transform = get_transform(grayscale=True)
    styles = []
    records = []
    letters = string.ascii_uppercase + string.ascii_lowercase
    with torch.inference_mode():
        for column, writer in enumerate(writers):
            # Exclude any isolated target letter from style references.
            available = [(i,x) for i,x in enumerate(dataset[writer]) if x['label'] not in letters]
            chosen = rng.sample(available, 15)
            references, tensors = [], []
            for j,(idx,item) in enumerate(chosen):
                im = item['img'].convert('L')
                assert im.height == 32
                padded = Image.new('L', (192,32), 255)
                padded.paste(im.crop((0,0,min(im.width,192),32)),(0,0))
                rel = f'references/writer_{writer}_{j:02d}.png'
                padded.save(out/rel)
                references.append(dict(dataset_index=idx, image_id=item.get('image_id'), text=item['label'], image=rel, sha256=sha256(out/rel)))
                tensors.append(transform(padded)[0])
            style = torch.stack(tensors).unsqueeze(0).to(args.device)
            memory = model.compute_style(style)
            styles.append(dict(sample=column+1, writer=writer, references=references))
            for char in letters:
                q,_,_ = converter.encode([char])
                fake = model.generate(memory,q.to(args.device))
                assert torch.isfinite(fake).all()
                assert tuple(fake.shape) == (1,1,32,16), fake.shape
                a = ((fake[0,0].cpu().numpy()+1)/2*255).astype(np.uint8)
                rel=f'samples/U{ord(char):04X}_sample{column+1}_writer{writer}.png'
                Image.fromarray(a).save(out/rel)
                records.append(dict(character=char,codepoint=f'U+{ord(char):04X}',case='upper' if char.isupper() else 'lower',sample=column+1,writer=writer,image=rel,sha256=sha256(out/rel),width=16,height=32))
            print(f'Generated writer {writer}: 52 letters ({column+1}/5)',flush=True)
    lookup={(r['character'],r['sample']):r for r in records}
    title_font, label_font, small_font = font(27), font(23), font(17)

    def sheet(chars,title):
        im=Image.new('RGB',(1240,1754),'white'); d=ImageDraw.Draw(im)
        d.text((45,35),title,font=title_font,fill='#172238')
        d.text((45,82),'Original author checkpoint | IAM test writers | each cell is one isolated query',font=small_font,fill='#4c586a')
        d.text((45,110),'Native 16 x 32 px; preview enlarged 3x (nearest neighbor); no retouching',font=small_font,fill='#4c586a')
        for c,w in enumerate(writers):d.text((173+c*205,160),f'S{c+1} / writer {w}',font=small_font,fill='#172238')
        for row,char in enumerate(chars):
            y=205+row*112
            if row%2==0:d.rectangle((40,y-6,1200,y+103),fill='#f5f7fa')
            d.text((62,y+31),char,font=label_font,fill='#172238')
            d.text((60,y+65),f'U+{ord(char):04X}',font=font(13),fill='#626c7a')
            for col in range(5):
                raw=Image.open(out/lookup[char,col+1]['image'])
                im.paste(raw.resize((48,96),Image.Resampling.NEAREST),(225+col*205,y))
        d.text((45,1708),'Fixed 15 references per writer; FP32 eval; add_noise=False; seed=742',font=small_font,fill='#4c586a')
        return im

    pages=[]
    for chars,title,name in [
        (letters[:13],'VATr++ | Uppercase A-M','uppercase_A-M.png'),
        (letters[13:26],'VATr++ | Uppercase N-Z','uppercase_N-Z.png'),
        (letters[26:39],'VATr++ | Lowercase a-m','lowercase_a-m.png'),
        (letters[39:],'VATr++ | Lowercase n-z','lowercase_n-z.png')]:
        panel=sheet(chars,title);panel.save(out/name);pages.append(panel)
    overview=Image.new('RGB',(2480,3508),'white')
    for i,im in enumerate(pages):overview.paste(im,((i%2)*1240,(i//2)*1754))
    overview.save(out/'contact_sheet_all.png')
    refs=Image.new('RGB',(1240,1754),'white');d=ImageDraw.Draw(refs)
    d.text((40,32),'VATr++ | Genuine IAM style references',font=title_font,fill='#172238')
    d.text((40,78),'15 fixed word images per test writer; inputs normalized to [-1, 1]',font=small_font,fill='#4c586a')
    for col,style in enumerate(styles):
        x=40+col*240
        d.text((x,125),f'S{col+1} / writer {style["writer"]}',font=small_font,fill='black')
        for row,r in enumerate(style['references']):
            y=175+row*98
            d.text((x,y),r['text'][:23],font=small_font,fill='#626c7a')
            refs.paste(Image.open(out/r['image']).convert('RGB'),(x,y+28))
    refs.save(out/'style_references.png');pages.append(refs)
    pages[0].save(out/'VATrpp_original_English_52x5.pdf',save_all=True,append_images=pages[1:],resolution=150.0,quality=100,subsampling=0,title='VATr++ Original English Checkpoint - 52 Letters x 5 Writers',author='Local checkpoint evaluation')
    with (out/'samples.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(records[0]));w.writeheader();w.writerows(records)
    metadata=dict(checkpoint=str(checkpoint_path),checkpoint_url=AUTHOR_URL,checkpoint_sha256=sha256(checkpoint_path),checkpoint_bytes=checkpoint_path.stat().st_size,checkpoint_epoch=state.get('epoch'),generator_tensors=len(weights),strict_load=True,source_repository='https://github.com/EDM-Research/VATr-pp',source_revision=subprocess.check_output(['git','-C',str(SOURCE),'rev-parse','HEAD'],text=True).strip(),dataset=str(dataset_path),dataset_url=DATA_URL,dataset_sha256=sha256(dataset_path),dataset_split='test',glyph_file=str(glyph_path),glyph_sha256=sha256(glyph_path),seed=args.seed,alphabet=cfg.alphabet,special_alphabet=cfg.special_alphabet,add_noise=cfg.add_noise,style_layout='original upstream view; unchanged',num_examples=15,precision='FP32',torch=torch.__version__,torchvision=__import__('torchvision').__version__,device=args.device,gpu=torch.cuda.get_device_name() if args.device.startswith('cuda') else None,characters=letters,samples_per_character=5,total_images=len(records),styles=styles,records=records,elapsed_seconds=round(time.time()-started,2),notes=['No training or fine-tuning; direct original author pth, not the third-party Hugging Face repack.','Five samples correspond to five fixed IAM test writers, not random noise repetitions.','Isolated 16x32 pixel characters; word and sentence quality is not measured.','No accuracy, CER or FID is claimed; this is a visual evaluation gallery.','Compatibility shims: skip redundant ImageNet initialization; allowlisted data-only pickle loader. All 234 generator tensors loaded strictly.'])
    (out/'run.json').write_text(json.dumps(metadata,ensure_ascii=False,indent=2,default=str))
    (out/'README_VI.md').write_text(f'''# Đánh giá checkpoint VATr++ gốc trên chữ cái tiếng Anh

52 chữ A–Z, a–z × 5 writer test IAM = 260 ảnh. Mỗi ô là một lần sinh riêng đúng một ký tự; không cắt từ ảnh alphabet hoặc từ/câu.

- [PDF 5 trang](VATrpp_original_English_52x5.pdf): 4 trang ký tự + 1 trang tham chiếu nét chữ.
- [Contact sheet đầy đủ](contact_sheet_all.png).
- [Ảnh tham chiếu](style_references.png).
- [Thông số, nguồn và SHA-256](run.json); [danh sách ảnh](samples.csv).

Dùng trực tiếp [vatrpp.pth của tác giả]({AUTHOR_URL}) từ [thư mục liên kết trong README chính thức](https://drive.google.com/drive/folders/13rJhjl7VsyiXlPTBvnp1EKkKEhckLalr), không dùng checkpoint fine-tune tiếng Việt hoặc bản đóng gói Hugging Face. SHA-256: `{metadata['checkpoint_sha256']}`. Code chính thức revision `{metadata['source_revision']}`; strict load đủ {len(weights)} tensor generator, không thiếu/thừa key. Epoch lưu trong checkpoint: {state.get('epoch')}.

5 cột tương ứng writer {', '.join(writers)}; chọn ngẫu nhiên bằng seed {args.seed} từ test split, không chọn theo chất lượng đầu ra. Mỗi writer dùng 15 ảnh từ cố định, lấy không hoàn lại, loại tham chiếu có transcript trùng nguyên ký tự mục tiêu. Các ảnh từ vẫn có thể chứa chữ cái mục tiêu: đây là style conditioning bình thường. Không có tối ưu hoặc huấn luyện trên writer này. Chưa kiểm chứng độc lập lịch sử train của checkpoint; test split là nhãn của dữ liệu phát hành.

Generator gốc, layout gốc, eval FP32, add_noise=False như mặc định CLI gốc. Tắt tải ImageNet khởi tạo vì toàn bộ tensor encoder được ghi đè bằng checkpoint strict; loader pickle chỉ cho phép PIL.Image và các kiểu NumPy cần thiết. Môi trường torch {torch.__version__}; khác phiên bản 1.13.1 được README upstream đề xuất, nên không khẳng định tái lập bit-for-bit môi trường bài báo.

Ảnh gốc 16×32 pixel, lưu nguyên grayscale PNG trong samples/. Contact sheet phóng 3× nearest-neighbor; không làm nét hoặc sửa nét chữ. PDF là bản xem; PNG gốc giữ nguyên pixel. Đây là đánh giá trực quan chữ đơn, chưa có chấm điểm người đọc/OCR độc lập và không đại diện chất lượng sinh từ/câu. Phạm vi là 52 chữ cái, không gồm chữ số/dấu câu.

Tái lập từ workspace (đổi --output sang thư mục chưa tồn tại):

```bash
VATr-pp/.venv-infer/bin/python VATr-pp/scripts/evaluate_original_english_alphabet.py --output VATr-pp/outputs/original_english_alphabet_rerun
```
''')
    print(json.dumps({k:metadata[k] for k in ['total_images','generator_tensors','checkpoint_sha256','elapsed_seconds']})+' output='+str(out),flush=True)


if __name__=='__main__':
    main()
