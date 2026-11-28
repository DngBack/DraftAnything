"""RQ5 (plan 261126_01, Phase 3.1): does synthetic data teach an OCR the held-out characters?

Train a CRNN from scratch on the VN TRAIN split with the holdout filter (no image with a held-out
character, either case; no HAT) plus, optionally, synthetic words from scripts/make_synth.py
(a share --p-syn of every batch). Evaluate the LAST checkpoint (no selection on val) on the 30 val
writers (real images, never seen by any generator or by this OCR):
  * held-out characters: char accuracy at their positions (aligned), word accuracy of words with one;
  * control: CER of words without a held-out character (does synthetic data hurt?);
  * sibling rate at held-out positions (same base, other marks).
--oracle trains on the unfiltered train split (upper bound: real images of the held-out characters).
--init CKPT: fine-tune from a trained OCR (e.g. the real-only run) instead of from scratch.
--reeval DIR: re-score DIR/last.pt with the current evaluation (writes final.json, keeps the old one as final_v0.json).

    python scripts/train_downstream_ocr.py --out runs/rq5/none_s0
    python scripts/train_downstream_ocr.py --synth runs/synth/nfd.npz --out runs/rq5/nfd_s0
"""
import argparse
import json
import os
import random
import sys
import time
import unicodedata as ud
from pathlib import Path

import h5py
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from partscribe.datasets import fit_width, to_ink  # noqa: E402
from partscribe.evaluator import ARCHS, Codec, align, ctc_loss, sibling  # noqa: E402
from partscribe.holdout import held_chars  # noqa: E402
from partscribe.runtime import VATR, write_json  # noqa: E402

MAX_W = 512
HELD = set(held_chars('vn')) | {c.upper() for c in held_chars('vn')}


def load_real(data_dir, manifest, split, oracle):
    man = json.loads(Path(manifest).read_text())
    with h5py.File(Path(data_dir) / ('test.h5' if split == 'test' else 'train.h5'), 'r') as f:
        px, st, wd, wid = f['imgs'][:], f['img_seek_idxs'][:], f['img_lens'][:], f['wids'][:]
        lbs, ls, ll = f['lbs'][:], f['lb_seek_idxs'][:], f['lb_lens'][:]
    items = []
    for i in man['indices'][split]:
        if wid[i] >= 295:                          # HAT pseudo-writers: not used here
            continue
        t = ud.normalize('NFC', ''.join(map(chr, lbs[ls[i]:ls[i] + ll[i]])))
        if split == 'train' and not oracle and not HELD.isdisjoint(t):
            continue
        items.append((0, int(st[i]), int(wd[i]), t, 0 if wid[i] < 106 else 1, int(wid[i])))
    return px, items


def load_synth(path, k):
    d = np.load(path)
    texts = json.loads(str(d['texts']))
    return d['imgs'], [(k, int(s), int(l), t, 2, -1) for s, l, t in zip(d['seek'], d['lens'], texts)]


def batch(pxs, items):
    imgs = [fit_width(pxs[p][:, a:a + w], MAX_W) for p, a, w, *_ in items]
    W = max(i.shape[1] for i in imgs)
    x = torch.zeros(len(imgs), 1, imgs[0].shape[0], W)
    for k, im in enumerate(imgs):
        x[k, 0, :, :im.shape[1]] = to_ink(im)
    return x, torch.tensor([i.shape[1] for i in imgs]), [it[3] for it in items]


@torch.no_grad()
def evaluate(net, pxs, items, codec, dev, bs=256):
    net.eval()
    # Width-sorted batches: with mixed widths the BiLSTM of the CRNN reads long padding and hallucinates
    # (CER 0.44 vs 0.09 on the same checkpoint, found 27/11/2026). Sorting keeps padding minimal.
    items = sorted(items, key=lambda it: it[2])
    r = dict(h_n=0, h_ok=0, h_sib=0, hw_n=0, hw_ok=0, c_edit=0, c_chars=0, edit=0, chars=0)
    per_char, per_writer = {}, {}
    for k in range(0, len(items), bs):
        x, w, texts = batch(pxs, items[k:k + bs])
        wids = [it[5] for it in items[k:k + bs]]
        with torch.autocast('cuda', torch.bfloat16):
            pred = codec.decode(net(x.to(dev)).float())
        for ref, hyp, wid in zip(texts, pred, wids):
            al, e = align(ref, hyp)
            r['edit'] += e
            r['chars'] += len(ref)
            if HELD.isdisjoint(ref):
                r['c_edit'] += e
                r['c_chars'] += len(ref)
                continue
            r['hw_n'] += 1
            r['hw_ok'] += hyp == ref
            for c, h in zip(ref, al):
                if c in HELD:
                    pc = per_char.setdefault(c, [0, 0])
                    pc[0] += 1
                    pc[1] += h == c
                    r['h_n'] += 1
                    r['h_ok'] += h == c
                    pw = per_writer.setdefault(str(wid), [0, 0])
                    pw[0] += h == c
                    pw[1] += 1
                    r['h_sib'] += h != c and bool(h) and sibling(c, h)
    net.train()
    return {'cer': r['edit'] / r['chars'], 'control_cer': r['c_edit'] / max(r['c_chars'], 1),
            'heldout_char_acc': r['h_ok'] / max(r['h_n'], 1), 'heldout_sibling': r['h_sib'] / max(r['h_n'], 1),
            'heldout_word_acc': r['hw_ok'] / max(r['hw_n'], 1), 'heldout_n': r['h_n'], 'heldout_words': r['hw_n'],
            'per_char': {c: v[1] / v[0] for c, v in sorted(per_char.items())},
            'per_writer_heldout': per_writer}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--vn-data', default='data/vn')
    ap.add_argument('--vn-manifest', default=str(VATR / 'files/vietnamese/manifest.json'))
    ap.add_argument('--synth', nargs='*', default=[])
    ap.add_argument('--p-syn', type=float, default=0.2)
    ap.add_argument('--oracle', action='store_true')
    ap.add_argument('--additive', action='store_true', help='add synthetic images on top of a full real batch (plan 01 §5.7)')
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--steps', type=int, default=30000)
    ap.add_argument('--bs', type=int, default=96)
    ap.add_argument('--lr', type=float, default=5e-4)
    ap.add_argument('--eval-every', type=int, default=10000)
    ap.add_argument('--arch', choices=list(ARCHS), default='crnn')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--reeval', action='store_true')
    ap.add_argument('--eval-split', default='val', choices=['val', 'test'],
                    help='--reeval only; test is sealed (plan 01 §5.11), needs PARTSCRIBE_OPEN_TEST=1, writes final_test.json')
    ap.add_argument('--init', type=Path, help='start from this last.pt (plan 01 §5.10: fine-tune a real-only OCR)')
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    if a.reeval:
        codec, dev = Codec(), 'cuda'
        if a.eval_split == 'test':
            assert os.environ.get('PARTSCRIBE_OPEN_TEST') == '1', 'test split is sealed (plan 01 §5.11)'
        px, val = load_real(a.vn_data, a.vn_manifest, a.eval_split, True)
        val = [it for it in val if it[3] and all(c in codec.index for c in it[3])]
        st = torch.load(a.out / 'last.pt', map_location='cpu')
        net = ARCHS[st['arch']](st['height']).to(dev)
        net.load_state_dict(st['model'])
        dst = a.out / ('final_test.json' if a.eval_split == 'test' else 'final.json')
        if a.eval_split == 'val' and dst.exists() and not (a.out / 'final_v0.json').exists():
            dst.rename(a.out / 'final_v0.json')
        rec = {'step': st['step'], 'eval': 'width-sorted (v1)', 'split': a.eval_split, **evaluate(net, [px], val, codec, dev)}
        write_json(dst, rec)
        print(json.dumps({k: v for k, v in rec.items() if k != 'per_char'}))
        return
    if (a.out / 'DONE').exists():
        print('done already')
        return
    dev = 'cuda'
    random.seed(a.seed)
    torch.manual_seed(a.seed)
    codec = Codec()
    px, train = load_real(a.vn_data, a.vn_manifest, 'train', a.oracle)
    _, val = load_real(a.vn_data, a.vn_manifest, 'val', True)
    pxs = [px]
    syn = []
    for k, p in enumerate(a.synth, 1):
        arr, its = load_synth(p, k)
        pxs.append(arr)
        syn += its
    ok = lambda it: it[3] and all(c in codec.index for c in it[3])
    train, val, syn = [it for it in train if ok(it)], [it for it in val if ok(it)], [it for it in syn if ok(it)]
    by_src = {s: [it for it in train if it[4] == s] for s in (0, 1)}
    net = ARCHS[a.arch](px.shape[0]).to(dev)
    if a.init:
        net.load_state_dict(torch.load(a.init, map_location='cpu')['model'])
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=a.steps, pct_start=0.05)
    write_json(a.out / 'config.json', {**{k: str(v) for k, v in vars(a).items()},
                                       'n_train': {k: len(v) for k, v in by_src.items()}, 'n_synth': len(syn),
                                       'n_val': len(val)})
    log, t0 = open(a.out / 'log.jsonl', 'a'), time.time()
    for step in range(1, a.steps + 1):
        if a.additive:   # real batch unchanged (bs real images) + round(p_syn * bs) synthetic images on top
            items = [random.choice(by_src[random.randrange(2)]) for _ in range(a.bs)]
            items += [random.choice(syn) for _ in range(round(a.p_syn * a.bs))] if syn else []
        else:            # synthetic images replace a share p_syn of the batch
            items = [random.choice(syn) if syn and random.random() < a.p_syn else random.choice(by_src[random.randrange(2)])
                     for _ in range(a.bs)]
        x, w, texts = batch(pxs, items)
        tg, tl = codec.encode(texts)
        with torch.autocast('cuda', torch.bfloat16):
            logits = net(x.to(dev))
        loss = ctc_loss(logits, tg, tl, w)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0)
        opt.step()
        sched.step()
        if step % a.eval_every == 0 or step == a.steps:
            rec = {'step': step, 'loss': loss.item(), **evaluate(net, pxs, val, codec, dev),
                   'elapsed_s': round(time.time() - t0)}
            log.write(json.dumps(rec, ensure_ascii=False) + '\n')
            log.flush()
            print(json.dumps({k: v for k, v in rec.items() if k != 'per_char'}), flush=True)
    torch.save({'model': net.state_dict(), 'height': px.shape[0], 'arch': a.arch, 'step': a.steps}, a.out / 'last.pt')
    write_json(a.out / 'final.json', rec)
    (a.out / 'DONE').write_text('ok')


if __name__ == '__main__':
    main()
