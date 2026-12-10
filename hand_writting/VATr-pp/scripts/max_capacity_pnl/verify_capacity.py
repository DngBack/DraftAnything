import copy
import json
from pathlib import Path
import torch
from train_vietnamese import model_args, seed_all
from data.vietnamese import load_manifest, PackedH5, collate
from models.model import Generator
from models.OCR_network import strLabelConverter
from capacity import expand_generator

root = Path(__file__).resolve().parent.parent
repo = root.parent.parent
seed_all(742)
torch.set_num_threads(4)
m = load_manifest(repo/'files/vietnamese/manifest.json')
parent_state = torch.load(root/'source_best.pth', map_location='cpu', weights_only=False)
cfg = model_args(m, 'cuda', False)
cfg.correct_style_layout = False
cfg.glyph_path = str(repo.parent/'artifacts/glyph_resolution_v4/V128/glyphs.pickle')
cfg.glyph_canvas = 128
cfg.glyph_encoder = 'cnn'
parent = Generator(cfg).cuda().eval()
parent.load_state_dict(parent_state['model']['G'], strict=True)
child_cfg = copy.deepcopy(cfg)
for k,v in dict(hidden_dim=1024,nheads=16,dim_feedforward=4096,enc_layers=8,dec_layers=8,dropout=.1).items():
    setattr(child_cfg,k,v)
child = Generator(child_cfg).cuda().eval()
transfer = expand_generator(child, parent_state['model']['G'])
dataset = PackedH5(m, style=True, num_examples=15)
batch = collate([dataset[0], dataset[100]])
style = batch['style'].cuda()
converter = strLabelConverter(m['alphabet'])
query, _, _ = converter.encode(['NGUYỄN', 'Trường Ễ ấ 123'])
query = query.cuda()
with torch.no_grad():
    a = parent.generate(parent.compute_style(style),query)
    b = child.generate(child.compute_style(style),query)
    diff = (a-b).abs()
    result = dict(parent_step=parent_state['step'], parent_parameters=sum(p.numel() for p in parent.parameters()),
                  child_parameters=transfer['parameters'], output_shape=list(b.shape),
                  max_abs_error=float(diff.max()), mean_abs_error=float(diff.mean()),
                  fp32_close=bool(diff.max() < .02 and diff.mean() < 2e-4),
                  transfer_counts={k:len(transfer[k]) for k in ['exact_copy','widened','identity_layers']})
# FP64 separates mathematical transfer correctness from FP32 kernel roundoff.
parent.double(); child.double()
with torch.no_grad():
    a64 = parent.generate(parent.compute_style(style.double()),query)
    b64 = child.generate(child.compute_style(style.double()),query)
    result['fp64_max_abs_error'] = float((a64-b64).abs().max())
    result['output_equivalence_passed'] = bool(torch.allclose(a64,b64,atol=1e-7,rtol=1e-7))
assert result['output_equivalence_passed'] and result['fp32_close'], result
parent.float(); child.float()
child.train()
loss = child.generate(child.compute_style(style),query).square().mean()
loss.backward()
result['backward_finite'] = all(bool(torch.isfinite(p.grad).all()) for p in child.parameters() if p.grad is not None)
result['parameters_with_gradient'] = sum(p.grad is not None for p in child.parameters())
result['peak_allocated_gib'] = torch.cuda.max_memory_allocated()/1024**3
assert result['backward_finite']
(root/'verification.json').write_text(json.dumps(result, indent=2))
print(json.dumps(result,indent=2))
