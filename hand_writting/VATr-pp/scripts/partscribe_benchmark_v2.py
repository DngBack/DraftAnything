"""Render benchmark v2 with one or more PartScribe checkpoints (EMA) using the same words, writers and (where the
holdout allows) the same 15 style images as the VATr++ run; all checkpoints are shuffled into one blind kit.

    python scripts/partscribe_benchmark_v2.py --out runs/X --ckpt v3_350k=runs/gen_vn_nfd_v3/snap_350000.pt [--ckpt ...]
(checkpoint paths relative to PartScribe/)"""
import argparse, hashlib, json, random, sys, unicodedata
from pathlib import Path
import numpy as np, torch
from PIL import Image, ImageDraw, ImageFont
VATR = Path(__file__).resolve().parents[1]
PS = VATR.parent/'PartScribe'
sys.path.insert(0, str(PS))
from partscribe.datasets import Batcher, load_vn
from partscribe.generator import Config, PartScribe
from partscribe.holdout import held_chars
from partscribe.runtime import load_vae
from partscribe.vae import decode_generated

V2 = VATR/'runs/claude_blind_grading_v2_261125'
FONT = '/opt/conda/fonts/DejaVuSans.ttf'

def render(tag, ckpt_path, ds, batcher, pos, refs, items, vae, vstate, dev):
    st = torch.load(PS/ckpt_path, map_location='cpu', weights_only=False)
    model = PartScribe(Config(**st['meta']['config']), None).to(dev).eval()
    model.load_state_dict(st['ema'])
    gen = torch.Generator(device=dev).manual_seed(0)
    out_items, support_log = [], {}
    for w in sorted({v['writer'] for v in items.values()}):
        sup = [pos[i] for i in refs[w] if i in pos]
        replaced = 15 - len(sup)
        rng = random.Random(w)
        sup += rng.sample([j for j in ds.pools[w] if j not in sup], replaced)
        support_log[w] = {'kept_from_vatrpp': 15 - replaced, 'replaced': replaced}
        words = [v for v in items.values() if v['writer'] == w]
        for s in range(0, len(words), 32):
            chunk = words[s:s+32]
            b = batcher.collate([sup[0]]*len(chunk), [tuple(sup)]*len(chunk))
            with torch.no_grad():
                z, lw = model.sample([c['reference'] for c in chunk], b['support'].to(dev), b['support_width'].to(dev),
                                     vstate['height'], 50, 3.0, 1.5, generator=gen)
                img, _ = decode_generated(vae, z, lw)
            for c, im in zip(chunk, img):
                a = (1 - im[0].clamp(0, 1)).cpu().numpy()
                cols = np.where(a.min(0) < .9)[0]
                a = a[:, :cols.max()+3] if len(cols) else a
                out_items.append(dict(c, source=tag, img=Image.fromarray((a*255).astype('uint8'))))
    del model
    return out_items, support_log, hashlib.sha256((PS/ckpt_path).read_bytes()).hexdigest()

def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--ckpt', action='append', required=True, help='tag=path relative to PartScribe/')
    a = ap.parse_args(); OUT = a.out
    (OUT/'crops').mkdir(parents=True, exist_ok=True); (OUT/'sheets').mkdir(exist_ok=True)
    dev = 'cuda'
    vae, vstate = load_vae(PS/'runs/vae_vn32/final.pt', dev)
    ds = load_vn(VATR/'files/vietnamese/manifest.json', PS/'data/vn', 'val', True)
    batcher = Batcher(ds, lambda t: True, n_support=15, support_width=192, seed=0)
    pos = {int(h): k for k, h in enumerate(ds.ids)}
    refs = {r['writer']: [x['index'] for x in r['references']] for r in json.loads((V2/'_bench_refs/benchmark_references.json').read_text())['styles']}
    held = set(held_chars('vn')) | {c.upper() for c in held_chars('vn')}
    items = {}
    for r in json.loads((V2/'graded_rows.json').read_text(encoding='utf-8')):
        if r['source'] == 'step0':
            items[(r['part'], r['reference'])] = dict(part=r['part'], reference=r['reference'], writer=r['writer'], target=r['target'],
                                                      valid=r['valid'], zero_shot_for_partscribe=bool(held & set(r['reference'])))
    out_items, ckpt_meta = [], {}
    for spec in a.ckpt:
        tag, path = spec.split('=', 1)
        got, sup_log, sha = render(tag, path, ds, batcher, pos, refs, items, vae, vstate, dev)
        out_items += got; ckpt_meta[tag] = {'path': path, 'weights': 'ema', 'sha256': sha}
    support_log = sup_log
    rng = random.Random(20261127); rng.shuffle(out_items)
    ids = rng.sample(range(100000, 1000000), len(out_items))
    font = ImageFont.truetype(FONT, 22); scale, cw, ch, nc = 3, 620, 116, 2
    key = []
    for it, i in zip(out_items, ids):
        it['id'] = i; it['img'].save(OUT/'crops'/f'{i}.png'); key.append({k: v for k, v in it.items() if k != 'img'})
    for s in range(0, len(out_items), 20):
        chunk = out_items[s:s+20]; sheet = Image.new('RGB', (cw*nc, ch*((len(chunk)+1)//2)), 'white'); d = ImageDraw.Draw(sheet)
        for k, it in enumerate(chunk):
            x, y = (k % nc)*cw, (k//nc)*ch
            im = it['img'].resize((it['img'].width*scale, it['img'].height*scale), Image.Resampling.BICUBIC)
            if im.width > cw-100: im = im.resize((cw-100, im.height), Image.Resampling.BICUBIC)
            d.text((x+4, y+35), str(it['id']), fill=(0, 0, 200), font=font); sheet.paste(im.convert('RGB'), (x+90, y+6))
            d.rectangle([x, y, x+cw-1, y+ch-1], outline=(210, 210, 210))
        sheet.save(OUT/'sheets'/f'sheet_{s//20+1:02d}.png')
    (OUT/'KEY_DO_NOT_OPEN_UNTIL_GRADED.json').write_text(json.dumps(key, ensure_ascii=False, indent=1), encoding='utf-8')
    (OUT/'sheet_order.json').write_text(json.dumps([[it['id'] for it in out_items[s:s+20]] for s in range(0, len(out_items), 20)]))
    meta = dict(checkpoints=ckpt_meta, vae='runs/vae_vn32/final.pt', steps=50, w_content=3.0, w_style=1.5, seed=0,
                supports=support_log, n_items=len(out_items), n_zero_shot_per_checkpoint=sum(it['zero_shot_for_partscribe'] for it in out_items)//len(ckpt_meta))
    (OUT/'run_meta.json').write_text(json.dumps(meta, ensure_ascii=False, indent=1))
    print(json.dumps({k: v for k, v in meta.items()}, ensure_ascii=False))

if __name__ == '__main__':
    main()
