"""Illustrations of the (noise, t) input of the PartScribe DiT. Run from hand_writting/PartScribe."""
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

ROOT = Path.cwd()
sys.path.insert(0, str(ROOT))
from partscribe import flow  # noqa: E402
from partscribe import generator as gen_mod  # noqa: E402
from partscribe.datasets import Batcher, load_vn  # noqa: E402
from partscribe.evaluator import Codec, align, load_ocr  # noqa: E402
from partscribe.generator import Config, PartScribe  # noqa: E402
from partscribe.runtime import VATR, load_vae  # noqa: E402
from partscribe.vae import FACTOR, decode_generated  # noqa: E402

OUT = Path(sys.argv[1]); OUT.mkdir(parents=True, exist_ok=True)
DEV = 'cuda'
FONT = ImageFont.truetype('/opt/conda/fonts/DejaVuSans.ttf', 20)
N = 16
log = {}

st = torch.load(ROOT / 'runs/gen_vn_nfd_v3/snap_350000.pt', map_location='cpu', weights_only=False)
model = PartScribe(Config(**st['meta']['config']), None).to(DEV).eval()
model.load_state_dict(st['ema'])
vae, vstate = load_vae(ROOT / 'runs/vae_vn32/final.pt', DEV)
H = vstate['height']
ds = load_vn(str(VATR / 'files/vietnamese/manifest.json'), str(ROOT / 'data/vn'), 'val', apply_holdout=True)
bt = Batcher(ds, lambda t: True, n_support=15, support_width=st['meta'].get('support_width'), seed=0)
ocr, codec = load_ocr(ROOT / 'runs/eval_ocr_vn/best.pt', DEV), Codec()


def to_img(ink, scale=3):
    a = ((1 - ink.float().clamp(0, 1).cpu().numpy()) * 255).astype(np.uint8)
    im = Image.fromarray(a)
    return im.resize((im.width * scale, im.height * scale), Image.LANCZOS)


def grid(rows, header, labels, path, label_w=200, pad=14):
    ncol = max(len(r) for r in rows)
    cw = [max(r[c].width for r in rows if c < len(r)) for c in range(ncol)]
    rh = [max(im.height for im in r) for r in rows]
    W = label_w + sum(cw) + pad * (ncol + 1)
    Hh = (40 if header else 0) + sum(rh) + pad * (len(rows) + 1)
    out = Image.new('L', (W, Hh), 255)
    d = ImageDraw.Draw(out)
    if header:
        x = label_w + pad
        for c in range(ncol):
            d.text((x, 10), header[c], fill=0, font=FONT); x += cw[c] + pad
    y = (40 if header else 0) + pad
    for r, lab, h in zip(rows, labels, rh):
        d.text((8, y + h // 2 - 12), lab, fill=0, font=FONT)
        x = label_w + pad
        for c, im in enumerate(r):
            out.paste(im, (x, y)); x += cw[c] + pad
        y += h + pad
    out.save(path)


def batch_for(writer, n):
    i = bt.targets[writer][0]
    sup = bt.support_for(i)
    return bt.collate([i] * n, [sup] * n)


@torch.no_grad()
def read(img, wpx):
    x = torch.zeros(img.shape[0], 1, img.shape[2], int(wpx.max()))
    for k in range(img.shape[0]):
        x[k, 0, :, :int(wpx[k])] = img[k, 0, :, :int(wpx[k])].cpu()
    with torch.autocast('cuda', torch.bfloat16):
        return codec.decode(ocr(x.to(DEV)).float())


@torch.no_grad()
def sample_rec(texts, b, seed, steps=50, keep_at=(0, 10, 20, 30, 40, 45, 49)):
    keep = {}
    orig = flow.euler

    def euler_rec(velocity_fn, noise, steps=steps):
        x = noise
        ts = torch.linspace(1, 0, steps + 1, device=noise.device)
        for k in range(steps):
            t = ts[k].expand(x.shape[0])
            v = velocity_fn(x, t)
            if k in keep_at:
                keep[k] = (float(ts[k]), x.clone(), (x - ts[k] * v).clone())
            x = x + (ts[k + 1] - ts[k]) * v
        keep[steps] = (0.0, x.clone(), x.clone())
        return x

    gen_mod.flow.euler = euler_rec
    try:
        g = torch.Generator(device=DEV).manual_seed(seed)
        z, lw = model.sample(texts, b['support'].to(DEV), b['support_width'].to(DEV), H, steps, 3.0, 1.5, generator=g)
    finally:
        gen_mod.flow.euler = orig
    return z, lw, keep


def support_img(b, k=0):
    return to_img(b['support'][0, k, :, :int(b['support_width'][0, k])], 2)


# ---- writers: first 8 val writers
writers = bt.writers[:8]

# ---- F3: best-of-N trajectories ------------------------------------------------
cases = [('Nguyễn', writers[1]), ('Hà Nội', writers[2]), ('mẹ', writers[3]), ('trường học', writers[5])]
best_idx = {}
rows_all, labels_all = [], []
for text, w in cases:
    b = batch_for(w, N)
    z, lw, keep = sample_rec([text] * N, b, seed=3)
    img, wpx = decode_generated(vae, z, lw)
    hyps = read(img, wpx)
    ed = [align(text.replace(' ', ''), h.replace(' ', ''))[1] for h in hyps]
    best = min(range(N), key=lambda k: ed[k])
    best_idx[(text, w)] = best
    log[f'traj {text} w{w}'] = {'correct': sum(e == 0 for e in ed), 'n': N, 'best': best, 'ocr_best': hyps[best]}
    rx, r0, head = [], [], []
    for k in sorted(keep):
        t, xt, x0 = keep[k]
        a, wp = decode_generated(vae, xt[best:best + 1], lw[best:best + 1])
        c, _ = decode_generated(vae, x0[best:best + 1], lw[best:best + 1])
        rx.append(to_img(a[0, 0, :, :int(wp[0])], 2)); r0.append(to_img(c[0, 0, :, :int(wp[0])], 2))
        head.append(f't={t:.2f}')
    grid([rx, r0], head, ['x_t', 'x̂₀ estimate'], OUT / f'traj_{len(rows_all)}.png', label_w=170)
    rows_all.append(text)
    print('traj', text, log[f'traj {text} w{w}'], flush=True)

# ---- F1 + F2: forward process on a real image, and one-pass denoising --------
w = writers[1]
cand = [i for i in bt.targets[w] if len(ds.texts[i]) >= 5][:1] or bt.targets[w][:1]
i = cand[0]
sup = bt.support_for(i)
b = bt.collate([i], [sup])
x = b['image'].to(DEV)
real_text = b['text'][0]
lat_w = torch.ceil(b['width'].to(DEV).float() / FACTOR)
z0 = vae.to_latent(x)
z0 = z0 * (torch.arange(z0.shape[-1], device=DEV)[None] < lat_w[:, None])[:, None, None]
g = torch.Generator(device=DEV).manual_seed(0)
eps = torch.randn(z0.shape, device=DEV, generator=g)
ts = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]
row_xt, row_x0 = [], []
with torch.no_grad():
    c, s, widths = model.condition([real_text], b['support'].to(DEV), b['support_width'].to(DEV))
    from partscribe.content import char_layout, fit_widths
    layout = char_layout(fit_widths(widths, lat_w))
    f = torch.zeros(1, dtype=torch.bool, device=DEV)

    def v_of(zt, tval):
        tt = torch.full((1,), tval, device=DEV)
        return model.dit(zt, tt, lat_w, s['g'], c, layout, s['memory'], s['memory_mask'], f, f).float()

    for t in ts:
        zt = (1 - t) * z0 + t * eps
        a, wp = decode_generated(vae, zt, lat_w)
        row_xt.append(to_img(a[0, 0, :, :int(wp[0])], 3))
        x0h = zt - t * v_of(zt, t)
        a, wp = decode_generated(vae, x0h, lat_w)
        row_x0.append(to_img(a[0, 0, :, :int(wp[0])], 3))
    grid([row_xt, row_x0], [f't={t:.1f}' for t in ts], ['x_t (input)', 'predicted x̂₀'], OUT / 'forward.png', label_w=190)

    # ---- F6: same x_t (true t=0.6), model told a different t
    t_true = 0.6
    zt = (1 - t_true) * z0 + t_true * eps
    row = []
    tg = [0.05, 0.3, 0.6, 0.9]
    for t in tg:
        x0h = zt - t * v_of(zt, t)
        a, wp = decode_generated(vae, x0h, lat_w)
        row.append(to_img(a[0, 0, :, :int(wp[0])], 3))
    a, wp = decode_generated(vae, zt, lat_w)
    grid([[to_img(a[0, 0, :, :int(wp[0])], 3)] + row],
         ['true x_t (t=0.6)'] + [f'told t={t}' + (' (true)' if t == t_true else '') for t in tg],
         [''], OUT / 'wrong_t.png', label_w=10)
    log['forward_text'] = real_text

# ---- F4: same text + writer, different noise --------------------------------
text, w = 'Việt Nam', writers[4]
b = batch_for(w, N)
g = torch.Generator(device=DEV).manual_seed(11)
with torch.no_grad():
    z, lw = model.sample([text] * N, b['support'].to(DEV), b['support_width'].to(DEV), H, 50, 3.0, 1.5, generator=g)
img, wpx = decode_generated(vae, z, lw)
hyps = read(img, wpx)
eds = [align(text.replace(' ', ''), hyps[k].replace(' ', ''))[1] for k in range(N)]
ok = sorted(range(N), key=lambda k: eds[k])[:6]
log['variety'] = {'correct': len([1 for h in hyps if align(text.replace(' ', ''), h.replace(' ', ''))[1] == 0]), 'n': N}
ims = [to_img(img[k, 0, :, :int(wpx[k])], 2) for k in ok]
grid([[support_img(b, 0), support_img(b, 1)], ims[:3], ims[3:6]],
     None, ['style', 'different', 'noise'], OUT / 'variety.png', label_w=130)

# ---- F5: number of Euler steps, same noise ----------------------------------
text, w = 'Nguyễn', writers[1]
b = batch_for(w, N)
best = best_idx[(text, w)]
row, head = [], []
for steps in (1, 2, 4, 8, 16, 50):
    g = torch.Generator(device=DEV).manual_seed(3)
    with torch.no_grad():
        z, lw = model.sample([text] * N, b['support'].to(DEV), b['support_width'].to(DEV), H, steps, 3.0, 1.5, generator=g)
    img, wpx = decode_generated(vae, z[best:best + 1], lw[best:best + 1])
    row.append(to_img(img[0, 0, :, :int(wpx[0])], 2)); head.append(f'{steps} steps')
grid([row], head, [''], OUT / 'steps.png', label_w=10)

# ---- t distribution ----------------------------------------------------------
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
tt = torch.sigmoid(torch.randn(400000)).numpy()
fig, ax = plt.subplots(figsize=(6, 2.6), dpi=150)
ax.hist(tt, bins=60, density=True, color='#4C78A8', alpha=0.85, label='logit-normal (PartScribe)')
ax.axhline(1.0, color='#888', ls='--', lw=1, label='uniform')
ax.set_xlabel('t (0 = clean, 1 = noise)'); ax.set_ylabel('density')
ax.spines[['top', 'right']].set_visible(False); ax.legend(frameon=False, fontsize=8)
fig.tight_layout(); fig.savefig(OUT / 't_dist.png'); plt.close(fig)

(OUT / 'log.json').write_text(json.dumps(log, ensure_ascii=False, indent=1))
print(json.dumps(log, ensure_ascii=False, indent=1))
