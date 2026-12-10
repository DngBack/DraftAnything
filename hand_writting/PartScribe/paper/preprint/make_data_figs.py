"""Data-pipeline and model-mechanism figures for the PartScribe explainer. Run from hand_writting/PartScribe."""
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

ROOT = Path.cwd()
sys.path.insert(0, str(ROOT))
from partscribe.content import char_layout  # noqa: E402
from partscribe.datasets import Batcher, ink_normalised, load_vn, to_ink, fit_width  # noqa: E402
from partscribe.evaluator import Codec, align, load_ocr  # noqa: E402
from partscribe.generator import Config, PartScribe  # noqa: E402
from partscribe.runtime import VATR, load_vae  # noqa: E402
from partscribe.vae import FACTOR, decode_generated  # noqa: E402

OUT = Path(sys.argv[1]); OUT.mkdir(parents=True, exist_ok=True)
DEV = 'cuda'
F = lambda s: ImageFont.truetype('/opt/conda/fonts/DejaVuSans.ttf', s)
FONT, FONT_S = F(20), F(16)
MAN = str(VATR / 'files/vietnamese/manifest.json')
log = {}


def ink_img(ink, scale=3):
    a = ((1 - torch.as_tensor(ink).float().clamp(0, 1).cpu().numpy()) * 255).astype(np.uint8)
    im = Image.fromarray(a).convert('RGB')
    return im.resize((im.width * scale, im.height * scale), Image.LANCZOS)


def raw_img(arr, scale=3):
    im = Image.fromarray(np.asarray(arr, np.uint8)).convert('RGB')
    return im.resize((im.width * scale, im.height * scale), Image.LANCZOS)


def grid(rows, header, labels, path, label_w=200, pad=14, caps=None):
    ncol = max(len(r) for r in rows)
    cw = [max(r[c].width for r in rows if c < len(r)) for c in range(ncol)]
    capH = 22 if caps else 0
    rh = [max(im.height for im in r) + capH for r in rows]
    W = label_w + sum(cw) + pad * (ncol + 1)
    H = (40 if header else 0) + sum(rh) + pad * (len(rows) + 1)
    out = Image.new('RGB', (W, H), 'white')
    d = ImageDraw.Draw(out)
    if header:
        x = label_w + pad
        for c in range(ncol):
            d.text((x, 10), header[c], fill='black', font=FONT); x += cw[c] + pad
    y = (40 if header else 0) + pad
    for ri, (r, lab, h) in enumerate(zip(rows, labels, rh)):
        d.text((8, y + (h - capH) // 2 - 12), lab, fill='black', font=FONT)
        x = label_w + pad
        for c, im in enumerate(r):
            out.paste(im, (x, y))
            if caps and caps[ri] and c < len(caps[ri]):
                d.text((x, y + im.height + 2), caps[ri][c], fill=(90, 90, 90), font=FONT_S)
            x += cw[c] + pad
        y += h + pad
    out.save(path)


# ============================ data ==========================================
tr = load_vn(MAN, str(ROOT / 'data/vn'), 'train', apply_holdout=True)
va = load_vn(MAN, str(ROOT / 'data/vn'), 'val', apply_holdout=True)
rng = random.Random(5)

# ---- D1: sources -----------------------------------------------------------
def pick(ds, src, n, minlen=3):
    idx = [i for i in range(len(ds)) if ds.source_of(int(ds.writers[i])) == src and len(ds.texts[i]) >= minlen
           and ds.widths[i] <= 150]
    seen, out = set(), []
    for i in rng.sample(idx, 400):
        w = int(ds.writers[i])
        if w not in seen:
            seen.add(w); out.append(i)
        if len(out) == n:
            break
    return out

rows, labs, caps = [], [], []
for src in ('VNOnDB', 'ViHTGen'):
    ii = pick(tr, src, 6)
    rows.append([raw_img(tr.image(i), 2) for i in ii]); labs.append(src)
    caps.append([f'"{tr.texts[i]}" · w{int(tr.writers[i])}' for i in ii])
try:
    hat = load_vn(MAN, str(ROOT / 'data/vn'), 'hat_ocr', apply_holdout=True)
    hi = [i for i in range(len(hat)) if 3 <= len(hat.texts[i]) and hat.widths[i] <= 150]
    rr = random.Random(2)
    cand = rr.sample(hi, 2000)
    # most illustrative: grey/uneven backgrounds (low 60th percentile) and some all-caps words
    grey = sorted(cand, key=lambda i: np.percentile(hat.image(i), 60))[:400]
    sel = rr.sample([i for i in grey if hat.texts[i].isupper()], 3) + rr.sample([i for i in grey if not hat.texts[i].isupper()], 3)
    rows.append([raw_img(hat.image(i), 2) for i in sel]); labs.append('HAT2023 raw')
    caps.append([f'"{hat.texts[i]}"' for i in sel])
    rows.append([ink_img(ink_normalised(hat.image(i)), 2) for i in sel]); labs.append('HAT normalised')
    caps.append(['background → 0, ink → 1'] + [''] * 5)
    log['hat_n'] = len(hat)
except Exception as e:  # noqa: BLE001
    log['hat_error'] = repr(e)
grid(rows, None, labs, OUT / 'data_sources.png', label_w=210, caps=caps)
print('sources', flush=True)

# ---- D2: one training target and its 15 supports ---------------------------
bt_va = Batcher(va, lambda t: True, n_support=15, seed=3)
w = bt_va.writers[4]
i = [k for k in bt_va.targets[w] if len(va.texts[k]) >= 4][0]
sup = bt_va.support_for(i)
b = bt_va.collate([i], [sup])
tgt = ink_img(b['image'][0, 0, :, :int(b['width'][0])], 3)
sims = [ink_img(b['support'][0, k, :, :int(b['support_width'][0, k])], 2) for k in range(15)]
rows = [[tgt]] + [sims[k:k + 5] for k in range(0, 15, 5)]
caps = [[f'target: "{va.texts[i]}"']] + [[f'"{va.texts[sup[k]]}" ({int(b["support_width"][0, k])} px)' for k in range(r, r + 5)] for r in range(0, 15, 5)]
grid(rows, None, ['target', 'support 1–5', 'support 6–10', 'support 11–15'], OUT / 'support_set.png', label_w=170, caps=caps)
log['support_writer'] = w
print('support', flush=True)

# ---- D3: multiword joining, naive vs baseline-aligned -----------------------
bt_tr = Batcher(tr, lambda t: True, n_support=15, seed=0, multiword=1.0, mark_weight=3.0)
pairs = []
rr = random.Random(9)
for _ in range(3000):
    w = rr.choice(bt_tr.writers)
    ts = bt_tr.targets[w]
    if len(ts) < 2:
        continue
    a_, b_ = rr.sample(ts, 2)
    ta, tb = tr.texts[a_], tr.texts[b_]
    if not (bt_tr._clean(a_) and bt_tr._clean(b_)) or any(c.isupper() for c in ta + tb) or not (3 <= len(ta) <= 6 and 3 <= len(tb) <= 6):
        continue
    ca, cb = bt_tr._core(to_ink(tr.image(a_))), bt_tr._core(to_ink(tr.image(b_)))
    if not ca or not cb:
        continue
    ha, hb = ca[1] - ca[0] + 1, cb[1] - cb[0] + 1
    mis = abs(ha - hb) / min(ha, hb) + abs(ca[1] - cb[1]) / 32
    pairs.append((mis, a_, b_))
pairs.sort(reverse=True)
rows, caps = [], []
for mis, a_, b_ in pairs[:4]:
    ia, ib = to_ink(tr.image(a_)), to_ink(tr.image(b_))
    naive = torch.cat([ia, torch.zeros(32, 12), ib], 1)
    joined, text = bt_tr._ink((a_, b_))
    rows.append([ink_img(naive, 3), ink_img(joined, 3)])
    caps.append([f'"{tr.texts[a_]}" + "{tr.texts[b_]}" (v2a)', f'"{text}" (v2)'])
grid(rows, ['v2a: naive concatenation', 'v2: shared baseline'], [''] * len(rows),
     OUT / 'multiword.png', label_w=10, caps=caps)
print('multiword', flush=True)

# ---- D4: mark weight map ----------------------------------------------------
want = ['ộ', 'ữ', 'ị', 'ặ', 'ở', 'ễ', 'ậ', 'ự']
import unicodedata as _ud
nm = lambda t: sum(len(_ud.normalize('NFD', c)) > 1 for c in t)
cand = [k for k in range(len(tr)) if nm(tr.texts[k]) >= 2 and any(c in tr.texts[k] for c in want)
        and 4 <= len(tr.texts[k]) <= 8 and bt_tr._clean(k)]
log['mark_cand'] = len(cand)
rr = random.Random(4)
rr.shuffle(cand)
sel, seen_t = [], set()
for k in cand:
    if tr.texts[k] not in seen_t:
        seen_t.add(tr.texts[k]); sel.append(k)
    if len(sel) == 4:
        break
rows = []
for k in sel:
    ink = to_ink(tr.image(k))
    m = bt_tr._mark_map(ink).numpy()
    base = np.asarray(ink_img(ink, 1))
    over = base.copy()
    mask = m > 1
    over[mask] = (0.35 * over[mask] + 0.65 * np.array([214, 39, 40])).astype(np.uint8)
    ink_on_mark = mask & (ink.numpy() > 0.3)
    over[ink_on_mark] = [214, 39, 40]
    im = Image.fromarray(over)
    rows.append([ink_img(ink, 3), im.resize((im.width * 3, im.height * 3), Image.NEAREST)])
grid(rows, ['target', 'loss weight (red = 1 + 3)'], [f'"{tr.texts[k]}"' for k in sel], OUT / 'mark_weight.png', label_w=150)
print('marks', flush=True)

# ---- D5: long-tail exposure -------------------------------------------------
from collections import Counter
cnt = Counter(''.join(tr.texts))
letters = [c for c, _ in cnt.most_common() if c.isalpha()]
picks = [letters[k] for k in (0, 5, 20, 40, 60, 80, 100, 115, 125, 135) if k < len(letters)]
bt_nat = Batcher(tr, lambda t: True, n_support=15, seed=0, rare_fraction=0.0)
bt_lt = Batcher(tr, lambda t: True, n_support=15, seed=0, rare_fraction=0.3)
e_nat, e_lt = bt_nat.exposure(picks), bt_lt.exposure(picks)
log['exposure'] = {c: {'count': cnt[c], 'natural': e_nat[c], 'longtail': e_lt[c]} for c in picks}
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
fig, ax = plt.subplots(figsize=(7.5, 3.0), dpi=150)
x = np.arange(len(picks))
ax.bar(x - 0.2, [e_nat[c] for c in picks], 0.4, label='natural frequency', color='#9DB4D6')
ax.bar(x + 0.2, [e_lt[c] for c in picks], 0.4, label='long-tail (rare_fraction 0.3)', color='#1F4FA3')
ax.set_yscale('log'); ax.set_xticks(x, [f'{c}\n{cnt[c]}' for c in picks])
ax.set_ylabel('P(target contains character)'); ax.set_xlabel('character (occurrences in training)')
for k, c in enumerate(picks):
    r = e_lt[c] / max(e_nat[c], 1e-9)
    ax.text(k + 0.2, e_lt[c] * 1.15, f'×{r:.1f}', ha='center', fontsize=7)
ax.spines[['top', 'right']].set_visible(False); ax.legend(frameon=False, fontsize=8)
fig.tight_layout(); fig.savefig(OUT / 'longtail_exposure.png'); plt.close(fig)
print('longtail', flush=True)
del tr

# ============================ model =========================================
st = torch.load(ROOT / 'runs/gen_vn_nfd_v3/snap_350000.pt', map_location='cpu', weights_only=False)
model = PartScribe(Config(**st['meta']['config']), None).to(DEV).eval()
model.load_state_dict(st['ema'])
vae, vstate = load_vae(ROOT / 'runs/vae_vn32/final.pt', DEV)
H = vstate['height']
bt = Batcher(va, lambda t: True, n_support=15, support_width=st['meta'].get('support_width'), seed=0)
ocr, codec = load_ocr(ROOT / 'runs/eval_ocr_vn/best.pt', DEV), Codec()


def batch_for(writer, n):
    i = bt.targets[writer][0]
    return bt.collate([i] * n, [bt.support_for(i)] * n)


@torch.no_grad()
def best_of(text, b, n=16, seed=0, wc=3.0, ws=1.5):
    g = torch.Generator(device=DEV).manual_seed(seed)
    z, lw = model.sample([text] * n, b['support'][:n].to(DEV), b['support_width'][:n].to(DEV), H, 50, wc, ws, generator=g)
    img, wpx = decode_generated(vae, z, lw)
    x = torch.zeros(n, 1, H, int(wpx.max()))
    for k in range(n):
        x[k, 0, :, :int(wpx[k])] = img[k, 0, :, :int(wpx[k])].cpu()
    with torch.autocast('cuda', torch.bfloat16):
        hyps = codec.decode(ocr(x.to(DEV)).float())
    ed = [align(text.replace(' ', ''), h.replace(' ', ''))[1] for h in hyps]
    k = min(range(n), key=lambda j: ed[j])
    return img[k, 0, :, :int(wpx[k])], k, sum(e == 0 for e in ed)


# ---- M1: width head layout overlay -----------------------------------------
rows, labs = [], []
for text, wi in (('Nguyễn', 1), ('lịch sử', 3), ('Trường Sa', 5)):
    w = bt.writers[wi]
    b = batch_for(w, 16)
    with torch.no_grad():
        c, s, widths = model.condition([text], b['support'][:1].to(DEV), b['support_width'][:1].to(DEV))
    img, k, nok = best_of(text, b)
    log[f'layout {text}'] = {'correct': nok, 'widths_latent_cols': [round(float(v), 2) for v in widths[0]]}
    sc = 4
    base = ink_img(img, sc)
    canvas = Image.new('RGB', (base.width, base.height + 30), 'white')
    canvas.paste(base, (0, 0))
    d = ImageDraw.Draw(canvas)
    right = torch.cumsum(widths[0], 0).tolist()
    left = [0.0] + right[:-1]
    for j, ch in enumerate(text):
        x0, x1 = left[j] * FACTOR * sc, right[j] * FACTOR * sc
        col = (31, 79, 163) if ch != ' ' else (170, 170, 170)
        d.line([(x1, 0), (x1, base.height)], fill=(150, 180, 230), width=2)
        d.text(((x0 + x1) / 2 - 6, base.height + 4), ch if ch != ' ' else '␣', fill=col, font=FONT)
    rows.append([canvas]); labs.append(f'w{w}')
grid(rows, None, labs, OUT / 'width_layout.png', label_w=70)
print('layout', flush=True)

# ---- M2: CFG grid ------------------------------------------------------------
text, w = 'Nguyễn', bt.writers[2]
b = batch_for(w, 1)
rows, labs = [], []
wcs, wss = (0.0, 1.0, 3.0, 5.0), (0.0, 1.5, 3.0)
for ws in wss:
    row = []
    for wc in wcs:
        g = torch.Generator(device=DEV).manual_seed(7)
        with torch.no_grad():
            z, lw = model.sample([text], b['support'].to(DEV), b['support_width'].to(DEV), H, 50, wc, ws, generator=g)
        img, wpx = decode_generated(vae, z, lw)
        row.append(ink_img(img[0, 0, :, :int(wpx[0])], 3))
    rows.append(row); labs.append(f'w_style = {ws}')
grid(rows, [f'w_content = {wc}' for wc in wcs], labs, OUT / 'cfg_grid.png', label_w=170)
log['cfg_writer'] = w
print('cfg', flush=True)

# ---- M3: same writer, held-out chars, best-of-16 -----------------------------
words = ['mẹ', 'vẻ đẹp', 'lễ hội', 'ngỡ ngàng', 'lịch sử', 'thẳng']
rows, labs, caps = [], [], []
for wi in (0, 2, 6):
    w = bt.writers[wi]
    b = batch_for(w, 16)
    row, cap = [ink_img(b['support'][0, 0, :, :int(b['support_width'][0, 0])], 2)], ['style']
    for t in words:
        im, k, nok = best_of(t, b, seed=1)
        row.append(ink_img(im, 2)); cap.append(f'OCR {nok}/16' if ' ' not in t else '')
    rows.append(row); labs.append(f'w{w}'); caps.append(cap)
grid(rows, ['style'] + words, labs, OUT / 'heldout_best.png', label_w=70, caps=caps)
print('heldout', flush=True)

# ============================ stage 1 slots ==================================
try:
    from partscribe.fonts import load_glyph_bank
    from partscribe.tokenizer import PartTokenizer
    glyphs, chars, fonts = load_glyph_bank(ROOT / 'data/glyphs_v1.npz')
    log['font_meta_keys'] = list(fonts[0].keys())
    stt = torch.load(ROOT / 'runs/tok_slots_strict/best.pt', map_location='cpu', weights_only=False)
    tok = PartTokenizer().to(DEV).eval(); tok.load_state_dict(stt['model'])
    fam, test_fonts = set(), []
    for m in fonts:
        if m.get('split') == 'test' and m['family'] not in fam and m.get('category') in ('SANS_SERIF', 'SERIF', 'HANDWRITING', 'DISPLAY', 'sans-serif', 'serif', 'handwriting', 'display'):
            fam.add(m['family']); test_fonts.append(m['index'])
    if len(test_fonts) < 6:
        test_fonts = [m['index'] for m in fonts if m.get('split') == 'test']
    log['slot_fonts'] = [(m['family'], m.get('category')) for m in fonts if m['index'] in test_fonts[:6]]
    show = ['ễ', 'Ê', 'ơ', 'ẹ', 'ữ', 'Ặ']
    pal = np.array([[31, 119, 180], [255, 127, 14], [44, 160, 44], [214, 39, 40], [148, 103, 189], [140, 86, 75]])
    rows, labs = [], []
    for fi in test_fonts[:4]:
        row = []
        for ch in show:
            ci, si = chars.index(ch), chars.index('n')
            x = torch.as_tensor(glyphs[fi, ci], device=DEV).float().div(255)[None, None]
            stl = torch.as_tensor(glyphs[fi, si], device=DEV).float().div(255)[None, None]
            with torch.no_grad():
                t_ = tok.tokenize(x)
                _, alpha, _ = tok.decode(t_, stl)
            a = alpha[0].cpu().numpy()                     # (S, 96, 96)
            ink = x[0, 0].cpu().numpy()
            owner = a.argmax(0)
            rgb = np.ones((96, 96, 3)) * 255
            m = ink > 0.3
            rgb[m] = pal[owner[m]]
            orig = (255 - ink * 255).astype(np.uint8)
            pair = np.concatenate([np.stack([orig] * 3, -1), np.full((96, 6, 3), 255), rgb], 1).astype(np.uint8)
            row.append(Image.fromarray(pair).resize((pair.shape[1] * 3 // 2, 144), Image.NEAREST))
        rows.append(row); labs.append(next(m['family'] for m in fonts if m['index'] == fi)[:14])
    grid(rows, show, labs, OUT / 'slots.png', label_w=170)
    print('slots', flush=True)
except Exception as e:  # noqa: BLE001
    log['slots_error'] = repr(e)
    print('slots error', e)

(OUT / 'log_data.json').write_text(json.dumps(log, ensure_ascii=False, indent=1))
print(json.dumps(log, ensure_ascii=False, indent=1))
