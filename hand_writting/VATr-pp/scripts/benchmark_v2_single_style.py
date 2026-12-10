"""Benchmark v2 (clean items) with ONE fixed style writer for all models: VATr++ step0/step100k and
PartScribe v2 300k / v3 350k, same 15 style images; all images shuffled into one blind kit."""
import argparse, hashlib, json, random, sys
from pathlib import Path
import numpy as np, torch
from PIL import Image, ImageDraw, ImageFont
VATR = Path(__file__).resolve().parents[1]; PS = VATR.parent/'PartScribe'
sys.path.insert(0, str(VATR)); sys.path.insert(0, str(PS))
from scripts.claude_blind_grading import CKPTS, FONT, load_g, to_img
from train_vietnamese import load_manifest, strLabelConverter
from util.vietnamese_uppercase import UppercaseBenchmark
from partscribe.datasets import Batcher, load_vn
from partscribe.generator import Config, PartScribe
from partscribe.holdout import held_chars
from partscribe.runtime import load_vae
from partscribe.vae import decode_generated

V2 = VATR/'runs/claude_blind_grading_v2_261125'
PS_CKPTS = {'v2_300k': 'runs/gen_vn_nfd_v2/snap_300000.pt', 'v3_350k': 'runs/gen_vn_nfd_v3/snap_350000.pt'}

def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--writer', type=int, required=True); ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--lowercase', action='store_true', help='render the clean items in lowercase')
    a = ap.parse_args(); out, W = a.out, a.writer
    (out/'crops').mkdir(parents=True, exist_ok=True); (out/'sheets').mkdir(exist_ok=True)
    held = set(held_chars('vn')) | {c.upper() for c in held_chars('vn')}
    case = (lambda t: t.lower()) if a.lowercase else (lambda t: t)
    items = [dict(part=r['part'], reference=case(r['reference']), target=r['target'] and case(r['target']), zero_shot_for_partscribe=bool(held & set(case(r['reference']))))
             for r in json.loads((V2/'graded_rows.json').read_text(encoding='utf-8')) if r['source'] == 'step0' and r['valid']]
    assert all(set(it['reference']) <= set(json.loads((VATR/'files/vietnamese/manifest.json').read_text())['alphabet']) for it in items)
    out_items, meta = [], {'writer': W, 'n_items': len(items), 'checkpoints': {}}
    # VATr++ (CPU, deterministic: no noise in G)
    manifest = load_manifest(Path(torch.load(CKPTS['step100k'], map_location='cpu', mmap=True, weights_only=False)['config']['manifest']))
    bench = UppercaseBenchmark(manifest, 15, out/'_bench_refs', 'cpu')
    style = bench.style_batch[[bench.writers.index(W)]]
    ref_idx = [x['index'] for x in json.loads((out/'_bench_refs/benchmark_references.json').read_text())['styles'][bench.writers.index(W)]['references']]
    conv = strLabelConverter(manifest['alphabet'])
    for tag, path in CKPTS.items():
        g = load_g(path, manifest, 'cpu')
        with torch.no_grad():
            mem = g.compute_style(style)
            for it in items:
                q, _, _ = conv.encode([it['reference']])
                out_items.append(dict(it, source=tag, img=to_img(g.generate(mem, q)[0, 0])))
        meta['checkpoints'][tag] = {'path': str(path)}
        del g
    # PartScribe (GPU), same 15 style images where the holdout allows
    dev = 'cuda'
    vae, vstate = load_vae(PS/'runs/vae_vn32/final.pt', dev)
    ds = load_vn(VATR/'files/vietnamese/manifest.json', PS/'data/vn', 'val', True)
    batcher = Batcher(ds, lambda t: True, n_support=15, support_width=192, seed=0)
    pos = {int(h): k for k, h in enumerate(ds.ids)}
    sup = [pos[i] for i in ref_idx if i in pos]
    meta['partscribe_support'] = {'kept_from_vatrpp': len(sup), 'replaced': 15 - len(sup)}
    sup += random.Random(W).sample([j for j in ds.pools[W] if j not in sup], 15 - len(sup))
    for tag, path in PS_CKPTS.items():
        st = torch.load(PS/path, map_location='cpu', weights_only=False)
        model = PartScribe(Config(**st['meta']['config']), None).to(dev).eval(); model.load_state_dict(st['ema'])
        gen = torch.Generator(device=dev).manual_seed(0)
        for s in range(0, len(items), 32):
            chunk = items[s:s+32]
            b = batcher.collate([sup[0]]*len(chunk), [tuple(sup)]*len(chunk))
            with torch.no_grad():
                z, lw = model.sample([c['reference'] for c in chunk], b['support'].to(dev), b['support_width'].to(dev), vstate['height'], 50, 3.0, 1.5, generator=gen)
                img, _ = decode_generated(vae, z, lw)
            for c, im in zip(chunk, img):
                x = (1 - im[0].clamp(0, 1)).cpu().numpy(); cols = np.where(x.min(0) < .9)[0]
                x = x[:, :cols.max()+3] if len(cols) else x
                out_items.append(dict(c, source=tag, img=Image.fromarray((x*255).astype('uint8'))))
        meta['checkpoints'][tag] = {'path': path, 'weights': 'ema', 'sha256': hashlib.sha256((PS/path).read_bytes()).hexdigest()}
        del model
    rng = random.Random(20261129 if a.lowercase else 20261128); rng.shuffle(out_items)
    ids = rng.sample(range(100000, 1000000), len(out_items))
    font = ImageFont.truetype(FONT, 22); cw, ch, nc = 620, 116, 2
    key = []
    for it, i in zip(out_items, ids):
        it['id'] = i; it['img'].save(out/'crops'/f'{i}.png'); key.append({k: v for k, v in it.items() if k != 'img'})
    for s in range(0, len(out_items), 20):
        chunk = out_items[s:s+20]; sheet = Image.new('RGB', (cw*nc, ch*((len(chunk)+1)//2)), 'white'); d = ImageDraw.Draw(sheet)
        for k, it in enumerate(chunk):
            x, y = (k % nc)*cw, (k//nc)*ch
            im = it['img'].convert('L'); im = im.resize((max(1, im.width*96//im.height), 96), Image.Resampling.BICUBIC)
            if im.width > cw-110: im = im.resize((cw-110, 96), Image.Resampling.BICUBIC)
            d.text((x+4, y+35), str(it['id']), fill=(0, 0, 200), font=font); sheet.paste(im.convert('RGB'), (x+100, y+8))
            d.rectangle([x, y, x+cw-1, y+ch-1], outline=(210, 210, 210))
        sheet.save(out/'sheets'/f'sheet_{s//20+1:02d}.png')
    (out/'KEY_DO_NOT_OPEN_UNTIL_GRADED.json').write_text(json.dumps(key, ensure_ascii=False, indent=1), encoding='utf-8')
    (out/'sheet_order.json').write_text(json.dumps([[it['id'] for it in out_items[s:s+20]] for s in range(0, len(out_items), 20)]))
    meta.update(images=len(out_items), sampling_partscribe=dict(steps=50, w_content=3.0, w_style=1.5, seed=0))
    (out/'run_meta.json').write_text(json.dumps(meta, ensure_ascii=False, indent=1))
    print(json.dumps(meta, ensure_ascii=False))

if __name__ == '__main__':
    main()
