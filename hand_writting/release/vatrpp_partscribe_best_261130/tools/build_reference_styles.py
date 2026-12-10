"""Build the reference-style image sets from each model's own TRAINING data.

Writers: 6 VNOnDB + 6 ViHTGen writers present in the train split of both models, plus 4 PNL
(uppercase) writers in both train sets (PartScribe holds out NV08/09/14/16/19, so they are skipped).
Per writer: 15 images (= the support size of both models), distinct transcripts, width <= 192 px
(no horizontal compression when padded to the 192 px support width), >= 2 characters.

Natural writers: images are picked from PartScribe's train split with its hold-out protocol v1
applied (stricter), and the SAME h5 indices are reused for VATr-pp after checking that index is in
VATr-pp's train split with the same label and identical pixels. PNL: PartScribe uses
data/pnl32.npz, VATr-pp the PNL rows of its merged h5; the same transcripts are matched per writer
where possible.

    python tools/build_reference_styles.py --repo /home/bachdx2/DraftAnything/hand_writting
"""
import argparse
import json
import random
import sys
import unicodedata as ud
from collections import defaultdict
from pathlib import Path

import h5py
import numpy as np
from PIL import Image

PKG = Path(__file__).resolve().parents[1]
N, MAX_W, SEED = 15, 192, 20261130
VATR_MANIFEST = '/home/giaphk/SpiS-GAN/data/VNOnDB_ViHTGen_HAT2023_PNL_v1.0/manifest.json'
PNL_WRITERS = ['NV01', 'NV02', 'NV10', 'NV22']
PNL_VATR = {'NV01': 103295, 'NV02': 103296, 'NV10': 103300, 'NV22': 103309}


def labels_of(f, idx):
    lbs, ls, ll = f['lbs'][:], f['lb_seek_idxs'][:], f['lb_lens'][:]
    return {i: ud.normalize('NFC', ''.join(map(chr, lbs[ls[i]:ls[i] + ll[i]]))) for i in idx}


def ok_text(t):
    return len(t) >= 2 and any(c.isalpha() for c in t)


def save_set(root, style_id, items, meta):
    d = root / style_id
    d.mkdir(parents=True, exist_ok=True)
    for k, (img, text, src) in enumerate(items):
        Image.fromarray(img).save(d / f'{k:02d}.png')
    (d / 'meta.json').write_text(json.dumps(meta | {'images': [
        {'file': f'{k:02d}.png', 'text': t, 'source_index': s, 'width': int(im.shape[1]), 'height': int(im.shape[0])}
        for k, (im, t, s) in enumerate(items)]}, ensure_ascii=False, indent=1))


def preview(root, ids, out):
    rows = []
    for sid in ids:
        ims = [np.asarray(Image.open(root / sid / f'{k:02d}.png')) for k in range(N)]
        rows.append(np.concatenate([np.pad(im, ((2, 2), (0, 8)), constant_values=255) for im in ims], 1))
    W = max(r.shape[1] for r in rows)
    sheet = np.concatenate([np.pad(r, ((0, 0), (0, W - r.shape[1])), constant_values=255) for r in rows])
    out.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(sheet).save(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--repo', type=Path, required=True)
    a = ap.parse_args()
    sys.path.insert(0, str(a.repo / 'PartScribe'))
    from partscribe.holdout import removed_vn_indices, contains_heldout

    rng = random.Random(SEED)
    ps_man = json.loads((a.repo / 'VATr-pp/files/vietnamese/manifest.json').read_text())
    vt_man = json.loads(Path(VATR_MANIFEST).read_text())
    ps_h5 = h5py.File(a.repo / 'PartScribe/data/vn/train.h5', 'r')
    vt_h5 = h5py.File(vt_man['source_train'], 'r')
    ps_pix, vt_pix = ps_h5['imgs'], vt_h5['imgs']
    ps_s, ps_w, ps_wid = ps_h5['img_seek_idxs'][:], ps_h5['img_lens'][:], ps_h5['wids'][:]
    vt_s, vt_w, vt_wid = vt_h5['img_seek_idxs'][:], vt_h5['img_lens'][:], vt_h5['wids'][:]
    ps_img = lambda i: ps_pix[:, int(ps_s[i]):int(ps_s[i]) + int(ps_w[i])]
    vt_img = lambda i: vt_pix[:, int(vt_s[i]):int(vt_s[i]) + int(vt_w[i])]

    drop = removed_vn_indices('train')
    ps_train = [i for i in ps_man['indices']['train'] if i not in drop and ps_wid[i] < 295]
    vt_train = set(vt_man['indices']['train'])
    ps_lab = labels_of(ps_h5, ps_train)
    vt_lab = labels_of(vt_h5, sorted(vt_train))

    # natural writers --------------------------------------------------------
    pools = defaultdict(list)
    for i in ps_train:
        t = ps_lab[i]
        if ps_w[i] <= MAX_W and ok_text(t) and not contains_heldout(t, 'vn') and i in vt_train \
                and vt_lab.get(i) == t and int(vt_wid[i]) == int(ps_wid[i]):
            pools[int(ps_wid[i])].append(i)
    eligible = {w: p for w, p in pools.items() if len({ps_lab[i] for i in p}) >= 3 * N}
    vnondb = sorted(w for w in eligible if w <= 105)
    vihtgen = sorted(w for w in eligible if 106 <= w < 295)
    chosen = sorted(rng.sample(vnondb, 6)) + sorted(rng.sample(vihtgen, 6))

    out = {'vatrpp': PKG / 'vatrpp/reference_styles', 'partscribe': PKG / 'partscribe/reference_styles'}
    index = {k: [] for k in out}
    for w in chosen:
        src = 'VNOnDB' if w <= 105 else 'ViHTGen'
        cand = pools[w][:]
        rng.shuffle(cand)
        picked, seen = [], set()
        for i in cand:
            if ps_lab[i] in seen:
                continue
            a_ps, a_vt = ps_img(i), vt_img(i)
            if a_ps.shape != a_vt.shape or not np.array_equal(a_ps, a_vt):
                continue
            picked.append(i); seen.add(ps_lab[i])
            if len(picked) == N:
                break
        assert len(picked) == N, w
        sid = f'{src.lower()}_w{w:03d}'
        for model in out:
            save_set(out[model], sid, [(ps_img(i), ps_lab[i], int(i)) for i in picked],
                     {'style_id': sid, 'source': src, 'writer_id': w, 'split': 'train',
                      'source_file': 'PartScribe/data/vn/train.h5' if model == 'partscribe' else vt_man['source_train'],
                      'note': 'same h5 indices and identical pixels in both models\' train data'})
            index[model].append({'style_id': sid, 'source': src, 'writer_id': w, 'n_images': N})

    # PNL writers -------------------------------------------------------------
    pj = json.loads((a.repo / 'PartScribe/data/pnl32.json').read_text())
    pz = np.load(a.repo / 'PartScribe/data/pnl32.npz', allow_pickle=False)
    vt_pnl = defaultdict(dict)
    for i, t in vt_lab.items():
        if int(vt_wid[i]) >= 103295 and vt_w[i] <= MAX_W and ok_text(t):
            vt_pnl[int(vt_wid[i])].setdefault(t, i)
    for nv in PNL_WRITERS:
        pw, vw = pj['writer_map'][nv], PNL_VATR[nv]
        assert nv not in pj['test_writers'] and vw in {int(vt_wid[i]) for i in vt_pnl[vw].values()}
        ps_items = {}
        for k, (sp, wr, t) in enumerate(zip(pj['split'], pj['writer'], pj['text'])):
            if sp == 'train' and int(wr) == pw and int(pz['widths'][k]) <= MAX_W and ok_text(t) and ' ' not in t:
                ps_items.setdefault(t, k)
        common = sorted(set(ps_items) & set(vt_pnl[vw]))
        texts = rng.sample(common, N) if len(common) >= N else common + rng.sample(
            sorted(set(ps_items) - set(common)), N - len(common))
        ps_imgs = []
        for t in texts:
            k = ps_items[t]
            s, wd = int(pz['starts'][k]), int(pz['widths'][k])
            ps_imgs.append((pz['pixels'][:, s:s + wd], t, int(k)))
        vt_texts = [t for t in texts if t in vt_pnl[vw]]
        vt_texts += rng.sample(sorted(set(vt_pnl[vw]) - set(vt_texts)), N - len(vt_texts))
        vt_imgs = [(vt_img(vt_pnl[vw][t]), t, int(vt_pnl[vw][t])) for t in vt_texts]
        sid = f'pnl_{nv.lower()}'
        save_set(out['partscribe'], sid, ps_imgs, {'style_id': sid, 'source': 'PNL', 'writer_id': pw, 'writer_code': nv,
                                                   'split': 'train', 'source_file': 'PartScribe/data/pnl32.npz'})
        save_set(out['vatrpp'], sid, vt_imgs, {'style_id': sid, 'source': 'PNL', 'writer_id': vw, 'writer_code': nv,
                                               'split': 'train', 'source_file': vt_man['source_train']})
        for model in out:
            index[model].append({'style_id': sid, 'source': 'PNL', 'writer_code': nv, 'n_images': N,
                                 'note': 'mostly UPPERCASE words'})

    for model, root in out.items():
        (root / 'index.json').write_text(json.dumps({
            'description': 'Reference style sets from the model\'s training data; 15 images per style (32 px high, '
                           'grayscale, dark ink on white). Use one folder as the style input.',
            'selection_seed': SEED, 'styles': index[model]}, ensure_ascii=False, indent=1))
        preview(root, [s['style_id'] for s in index[model]], PKG / model / 'previews/reference_styles.png')
        print(model, [s['style_id'] for s in index[model]])


if __name__ == '__main__':
    main()
