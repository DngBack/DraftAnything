"""Blind human-style grading kit: render uppercase benchmark crops for two checkpoints plus real
calibration crops, shuffle under random IDs, write contact sheets (ID only) and a separate key."""
import argparse, json, random, sys, unicodedata
from pathlib import Path
import h5py, numpy as np, torch
from PIL import Image, ImageDraw, ImageFont

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from train_vietnamese import Generator, load_manifest, model_args, strLabelConverter
from util.vietnamese_uppercase import UppercaseBenchmark, words, is_upper_accented

RUN = REPO/'runs/component176500_pnl_bs8_img50_query50_100000steps/train'
CKPTS = {'step0': REPO/'runs/weights_upload_261114/component_176500.pth', 'step100k': RUN/'checkpoint_100000.pth'}
WRITERS = [41, 155]
FONT = '/opt/conda/fonts/DejaVuSans.ttf'

def load_g(path, manifest, device):
    state = torch.load(path, map_location='cpu', weights_only=False)
    config = state['config']
    cfg = model_args(manifest, device, config.get('query_position', not config['legacy_generator_layout']))
    cfg.correct_style_layout = not config['legacy_generator_layout']
    for name, default in [('hidden_dim', 512), ('nheads', 8), ('dim_feedforward', 512), ('enc_layers', 3), ('dec_layers', 3), ('dropout', .1)]:
        setattr(cfg, name, config.get(name, default))
    g = Generator(cfg).to(device).eval()
    g.load_state_dict(state['model']['G'], strict=True)
    return g

def to_img(t):
    return Image.fromarray(((t.clamp(-1, 1).cpu().numpy()+1)*127.5).astype('uint8'))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--n-real', type=int, default=64)
    ap.add_argument('--per-sheet', type=int, default=20)
    a = ap.parse_args()
    out = a.out; (out/'sheets').mkdir(parents=True, exist_ok=True); (out/'crops').mkdir(exist_ok=True)
    device = 'cpu'
    manifest = load_manifest(Path(torch.load(CKPTS['step100k'], map_location='cpu', mmap=True, weights_only=False)['config']['manifest']))
    bench = UppercaseBenchmark(manifest, 15, out/'_bench_refs', device)
    cols = [bench.writers.index(w) for w in WRITERS]
    style = bench.style_batch[cols]
    conv = strLabelConverter(manifest['alphabet'])
    items = []
    for tag, path in CKPTS.items():
        g = load_g(path, manifest, device)
        with torch.no_grad():
            mem = g.compute_style(style)
            for w in words():
                q, _, _ = conv.encode([w])
                fake = g.generate(mem, q.repeat(len(WRITERS), 1))
                for r, writer in enumerate(WRITERS):
                    items.append(dict(source=tag, writer=writer, reference=w, img=to_img(fake[r, 0])))
        del g
    # real calibration: PNL images (writer ids >= 103295) whose label has an uppercase accented char
    f = h5py.File(manifest['source_train'], 'r')
    wids, starts, widths = f['wids'][:], f['img_seek_idxs'][:], f['img_lens'][:]
    lbs, ls, ll = f['lbs'][:], f['lb_seek_idxs'][:], f['lb_lens'][:]
    label = lambda i: unicodedata.normalize('NFC', ''.join(chr(int(c)) for c in lbs[ls[i]:ls[i]+ll[i]]))
    pnl = [i for i in np.where(wids >= 103295)[0]]
    pnl_labels = {i: label(i) for i in pnl}
    pnl_tokens = {t for s in pnl_labels.values() for t in s.split()}
    cand = [i for i in pnl if any(is_upper_accented(c) for c in pnl_labels[i]) and ' ' not in pnl_labels[i] and len(pnl_labels[i]) >= 2]
    rng = random.Random(20261125)
    for i in rng.sample(cand, a.n_real):
        img = Image.fromarray(f['imgs'][:, starts[i]:starts[i]+widths[i]])
        items.append(dict(source='real_pnl', writer=int(wids[i]), reference=pnl_labels[i], img=img))
    rng.shuffle(items)
    ids = rng.sample(range(1000, 10000), len(items))
    key = []
    font = ImageFont.truetype(FONT, 22)
    scale, cell_w, cell_h, ncol = 3, 620, 32*3+20, 2
    for n, (it, iid) in enumerate(zip(items, ids)):
        it['id'] = iid
        it['img'].save(out/'crops'/f'{iid}.png')
        key.append({k: v for k, v in it.items() if k != 'img'} | {'seen_in_pnl': it['reference'] in pnl_tokens or it['reference'] in pnl_labels.values()})
    for s in range(0, len(items), a.per_sheet):
        chunk = items[s:s+a.per_sheet]
        rows = (len(chunk)+ncol-1)//ncol
        sheet = Image.new('RGB', (cell_w*ncol, cell_h*rows), 'white'); d = ImageDraw.Draw(sheet)
        for k, it in enumerate(chunk):
            x, y = (k % ncol)*cell_w, (k//ncol)*cell_h
            im = it['img'].resize((it['img'].width*scale, 32*scale), Image.Resampling.BICUBIC)
            if im.width > cell_w-90: im = im.resize((cell_w-90, 32*scale), Image.Resampling.BICUBIC)
            d.text((x+4, y+35), str(it['id']), fill=(0, 0, 200), font=font)
            sheet.paste(im.convert('RGB'), (x+80, y+6))
            d.rectangle([x, y, x+cell_w-1, y+cell_h-1], outline=(210, 210, 210))
        sheet.save(out/'sheets'/f'sheet_{s//a.per_sheet+1:02d}.png')
    (out/'KEY_DO_NOT_OPEN_UNTIL_GRADED.json').write_text(json.dumps(key, ensure_ascii=False, indent=1), encoding='utf-8')
    (out/'sheet_order.json').write_text(json.dumps([[it['id'] for it in items[s:s+a.per_sheet]] for s in range(0, len(items), a.per_sheet)]))
    print(len(items), 'items;', (len(items)+a.per_sheet-1)//a.per_sheet, 'sheets')

if __name__ == '__main__':
    main()
