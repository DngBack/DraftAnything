"""Calibration for diagnose_glyph_confusion: cosine baselines, linear dependencies, private pixels, OCR on HAT uppercase."""
import json, sys, os, itertools, unicodedata as ud
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'VATr-pp')); sys.path.insert(0, str(ROOT/'scripts'))
from diagnose_glyph_confusion import cos, target_read
import torch
from data.vietnamese import load_manifest, PackedH5, collate
from models.model import Generator
from models.OCR_network import CRNN, strLabelConverter
from train_vietnamese import model_args, seed_all, decoded
out = ROOT/'artifacts/glyph_confusion_diagnosis'; os.chdir(ROOT/'VATr-pp'); seed_all(742)
state = torch.load(ROOT/'VATr-pp/runs/weights_upload_261114/component_176500_generator.pth', map_location='cpu', weights_only=False)
manifest = load_manifest(Path(state['config']['manifest']), verify_sources=False); alphabet = state['alphabet']
cfg = model_args(manifest, 'cuda', not state['config']['legacy_generator_layout']); cfg.correct_style_layout = not state['config']['legacy_generator_layout']
G = Generator(cfg).cuda().eval(); G.load_state_dict(state['model']['G'], strict=True)
ocr = CRNN(cfg).cuda().eval(); ocr.load_state_dict(torch.load(ROOT/'VATr-pp/runs/weights_upload_261114/benchmark_ocr.pth', map_location='cpu', weights_only=True))
conv = strLabelConverter(alphabet); idx = {c: i for i, c in enumerate(alphabet)}
X = G.query_embed.symbols_repr[1:].double().cpu().numpy(); W = G.query_embed.linear.weight.double().detach().cpu().numpy(); b = G.query_embed.linear.bias.double().detach().cpu().numpy()
E = X @ W.T + b
letters = [c for c in alphabet if c.isalpha()]
base = lambda c: ud.normalize('NFD', c)[0]
res = {}
# 1. cosine distributions: same-base vs different-base letter pairs
groups = defaultdict(list)
for a, c in itertools.combinations(letters, 2):
    k = 'same_base' if base(a).lower() == base(c).lower() and a.isupper() == c.isupper() else 'diff_base'
    groups[k].append((cos(X[idx[a]], X[idx[c]]), cos(E[idx[a]], E[idx[c]])))
for k, v in groups.items():
    v = np.array(v); res[f'cos_{k}'] = dict(n=len(v), bitmap_median=float(np.median(v[:, 0])), bitmap_p90=float(np.quantile(v[:, 0], .9)),
                                            emb_median=float(np.median(v[:, 1])), emb_p10=float(np.quantile(v[:, 1], .1)),
                                            frac_emb_gt_0_9=float((v[:, 1] > .9).mean()), frac_bitmap_gt_0_9=float((v[:, 0] > .9).mean()))
ex = {}
for a, c in [('a', 'o'), ('e', 'o'), ('n', 'u'), ('E', 'F'), ('O', 'Q'), ('C', 'G'), ('A', 'O'), ('h', 'b'), ('i', 'l')]:
    ex[f'{a}/{c}'] = dict(bitmap=cos(X[idx[a]], X[idx[c]]), emb=cos(E[idx[a]], E[idx[c]]))
res['examples_diff_base'] = ex
# 2. linear dependencies (additive composition) in bitmap space
def additive(a, base_c, src_marked, src_base):
    d1 = X[idx[a]] - X[idx[base_c]]; d2 = X[idx[src_marked]] - X[idx[src_base]]
    return dict(identical_mark_delta=bool(np.array_equal(d1, d2)), mark_pixels=int(np.abs(d1).sum()))
res['mark_delta_shared'] = {
    'È-E vs À-A': additive('È', 'E', 'À', 'A'), 'Ẻ-E vs Ả-A': additive('Ẻ', 'E', 'Ả', 'A'),
    'Ẽ-E vs Ã-A': additive('Ẽ', 'E', 'Ã', 'A'), 'Ê-E vs Â-A': additive('Ê', 'E', 'Â', 'A'),
    'Ễ-Ê vs Ẫ-Â': additive('Ễ', 'Ê', 'Ẫ', 'Â'), 'Ể-Ê vs Ẩ-Â': additive('Ể', 'Ê', 'Ẩ', 'Â'),
    'è-e vs à-a': additive('è', 'e', 'à', 'a'), 'ễ-ê vs ẫ-â': additive('ễ', 'ê', 'ẫ', 'â')}
# residual of each glyph on span of the other glyphs -> 0 means embedding fully determined by others
resid = {}
for c in alphabet:
    others = np.delete(X, idx[c], 0); A = np.c_[others, np.ones(len(others))].T
    coef, *_ = np.linalg.lstsq(A, np.r_[X[idx[c]], 1], rcond=None)
    resid[c] = float(np.linalg.norm(A @ coef - np.r_[X[idx[c]], 1]) / np.linalg.norm(X[idx[c]]))
res['frac_glyphs_in_span_of_others'] = float(np.mean([v < 1e-8 for v in resid.values()]))
res['span_residual_selected'] = {c: resid[c] for c in 'EÈÉẺẼẸÊỀẾỂỄỆeèéẻẽẹêềếểễệ'}
# 3. private pixels: which ink pixels of c are lit only in rarely-exposed glyphs
ds = PackedH5(manifest, 'train', style=False); lab = ds.labels
cnt = Counter(''.join(lab[i] for i in manifest['indices']['train'])) + Counter(''.join(lab[i] for i in manifest['indices']['hat_ocr']))
expo = np.array([cnt[c] for c in alphabet], float)
pix_expo = (X * expo[:, None]).sum(0)  # total exposure each pixel's W column gets
priv = {}
for c in 'EÈÉẺẼẸÊỀẾỂỄỆeèéẻẽẹêềếểễệOÒỎÕỖỔÔ':
    on = X[idx[c]] > 0
    priv[c] = dict(exposure=int(cnt[c]), ink=int(on.sum()), min_pixel_exposure=float(pix_expo[on].min()),
                   pixels_exposure_lt_500=int((pix_expo[on] < 500).sum()), median_pixel_exposure=float(np.median(pix_expo[on])))
res['pixel_exposure'] = priv
# 4. OCR supervisor on HAT images (OCR TRAINING data -> optimistic upper bound)
hat = PackedH5(manifest, 'train', style=False); hat.indices = list(manifest['indices']['hat_ocr'])
targets = set('ÈÉẺẼẸÊỀẾỂỄỆÒÓỎÕỌÔỒỐỔỖỘÀÁẢÃẠẤẦẨẪẬèéẻẽẹêềếểễệ')
keep = [k for k, i in enumerate(hat.indices) if set(lab[i]) & targets]
rng = np.random.default_rng(742); keep = sorted(rng.choice(keep, min(len(keep), 20000), replace=False).tolist())
sub = torch.utils.data.Subset(hat, keep)
hit, tot, conf = Counter(), Counter(), defaultdict(Counter)
with torch.inference_mode():
    for batch in torch.utils.data.DataLoader(sub, batch_size=128, collate_fn=collate, num_workers=4):
        for word, pred in zip(batch['label'], decoded(ocr(batch['img'].cuda()), batch['widths'], alphabet)):
            for k, c in enumerate(word):
                if c in targets:
                    r = target_read(pred, word, k); tot[c] += 1; hit[c] += r == c; conf[c][r or '∅'] += 1
res['ocr_on_hat_training_images'] = {c: dict(n=tot[c], recall=hit[c]/tot[c], top=conf[c].most_common(3)) for c in sorted(tot)}
# 5. decoder-state calibration: h_cos for different-base pairs, same styles as main script
val_style = PackedH5(manifest, 'val', style=True, num_examples=15); mems = []
for w in [35, 38, 111, 113, 58, 86, 151, 233]:
    k = [k for k, i in enumerate(val_style.indices) if int(val_style.writers[i]) == w][0]; seed_all(742)
    with torch.inference_mode(): mems.append(G.compute_style(val_style[k]['style'][None].cuda()))
@torch.inference_mode()
def hlast(ch, m):
    q, _, _ = conv.encode([ch]); q = q.cuda(); qe = G.query_embed(q); qe = (qe + G.pos_encoder(qe)) if G.args.query_position else qe; qe = qe.permute(1, 0, 2)
    return G.decoder(torch.zeros_like(qe), m, query_pos=qe, tgt_key_padding_mask=q.eq(0)).transpose(1, 2)[-1][0, 0].double().cpu().numpy()
cal = {}
for a, c in [('a', 'o'), ('e', 'o'), ('n', 'u'), ('A', 'O'), ('E', 'F'), ('C', 'G'), ('h', 'b'), ('E', 'O')]:
    cal[f'{a}/{c}'] = float(np.mean([cos(hlast(a, m), hlast(c, m)) for m in mems]))
res['h_cos_diff_base_isolated'] = cal
(out/'calibration.json').write_text(json.dumps(res, ensure_ascii=False, indent=1)); print(json.dumps(res, ensure_ascii=False, indent=1))
