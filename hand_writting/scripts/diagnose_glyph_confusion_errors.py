"""Classify generated-word OCR errors at the target position: frequent-sibling substitution vs deletion vs other."""
import json, sys, os, csv, unicodedata as ud
from collections import Counter
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'VATr-pp')); sys.path.insert(0, str(ROOT/'scripts'))
from diagnose_glyph_confusion import target_read
import torch
from data.vietnamese import load_manifest, PackedH5
from models.model import Generator
from models.OCR_network import CRNN, strLabelConverter
from train_vietnamese import model_args, seed_all, decoded
out = ROOT/'artifacts/glyph_confusion_diagnosis'; os.chdir(ROOT/'VATr-pp'); seed_all(742)
state = torch.load(ROOT/'VATr-pp/runs/weights_upload_261114/component_176500_generator.pth', map_location='cpu', weights_only=False)
manifest = load_manifest(Path(state['config']['manifest']), verify_sources=False); alphabet = state['alphabet']
cfg = model_args(manifest, 'cuda', not state['config']['legacy_generator_layout']); cfg.correct_style_layout = not state['config']['legacy_generator_layout']
G = Generator(cfg).cuda().eval(); G.load_state_dict(state['model']['G'], strict=True)
ocr = CRNN(cfg).cuda().eval(); ocr.load_state_dict(torch.load(ROOT/'VATr-pp/runs/weights_upload_261114/benchmark_ocr.pth', map_location='cpu', weights_only=True))
conv = strLabelConverter(alphabet)
expo = json.loads((out/'summary.json').read_text())['exposure']; E = {c: v['train'] + v['hat'] for c, v in expo.items()}
base = lambda c: ud.normalize('NFD', c)[0]
cases = json.loads((ROOT/'artifacts/unifont_high_cosine_generation/cases.json').read_text())
words = {}
for c in cases:
    for ctx in c['contexts']:
        words[ctx['a']] = ctx['target_index']; words[ctx['b']] = ctx['target_index']
val_style = PackedH5(manifest, 'val', style=True, num_examples=15); mems = []
for w in [35, 38, 111, 113, 58, 86, 151, 233]:
    k = [k for k, i in enumerate(val_style.indices) if int(val_style.writers[i]) == w][0]; seed_all(742)
    with torch.inference_mode(): mems.append(G.compute_style(val_style[k]['style'][None].cuda()))
kinds = {'upper': Counter(), 'lower': Counter()}; examples = Counter()
with torch.inference_mode():
    for word, t in words.items():
        q, _, _ = conv.encode([word]); q = q.cuda(); tgt = word[t]
        for m in mems:
            img = G.generate(m, q); pred = decoded(ocr(img.clamp(-1, 1)), torch.tensor([img.shape[-1]]), alphabet)[0]
            r = target_read(pred, word, t); cs = 'upper' if tgt.isupper() else 'lower'
            if r == tgt: k = 'correct'
            elif r == '': k = 'deleted'
            elif base(r).lower() == base(tgt).lower() and r.isupper() == tgt.isupper():
                k = 'same-base, MORE frequent sibling' if E.get(r, 0) > E.get(tgt, 0) else 'same-base, less frequent sibling'
            elif base(r).lower() == base(tgt).lower(): k = 'same letter, wrong case'
            else: k = 'other letter'
            kinds[cs][k] += 1
            if k.startswith('same-base'): examples[f'{tgt}->{r}'] += 1
res = {cs: {k: dict(n=n, frac=n/sum(v.values())) for k, n in v.most_common()} for cs, v in kinds.items()}
res['top_same_base_substitutions'] = examples.most_common(25)
res['n_words'] = len(words); res['n_styles'] = len(mems)
(out/'error_types.json').write_text(json.dumps(res, ensure_ascii=False, indent=1)); print(json.dumps(res, ensure_ascii=False, indent=1))
