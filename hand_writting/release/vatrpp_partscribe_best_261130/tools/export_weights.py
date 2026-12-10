"""Export inference-only weights from the training checkpoints (provenance record).

VATr-pp : runs/component176500_pnl_bs8_img50_query50_100000steps/train/checkpoint_100000.pth
          -> keep only the generator G (drop D, W, R, optimizers, RNG state).
PartScribe v3 (frozen, docs/final_v3_350k.json): runs/gen_vn_nfd_v3/snap_350000.pt
          -> keep only the EMA weights (the reported weights), config and meta.

    python tools/export_weights.py --repo /home/bachdx2/DraftAnything/hand_writting
"""
import argparse
import hashlib
import json
from pathlib import Path

import torch

PKG = Path(__file__).resolve().parents[1]
VATR_CKPT = 'VATr-pp/runs/component176500_pnl_bs8_img50_query50_100000steps/train/checkpoint_100000.pth'
PS_CKPT = 'PartScribe/runs/gen_vn_nfd_v3/snap_350000.pt'
PS_SHA = 'f3830dc258a0853e8481e53df04d510958462aac51418ca6853ca97f9d06efdc'   # final_v3_350k.json


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 24), b''):
            h.update(chunk)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--repo', type=Path, required=True)
    a = ap.parse_args()
    report = {}

    # VATr-pp -------------------------------------------------------------
    src = a.repo / VATR_CKPT
    st = torch.load(src, map_location='cpu', weights_only=False)
    assert st['stage'] == 'gan' and st['step'] == 100000
    cfg = st['config']
    out = {
        'format': 'vatrpp-generator-v1',
        'step': st['step'],
        'alphabet': st['alphabet'],
        'model': {k: cfg[k] for k in ('hidden_dim', 'nheads', 'dim_feedforward', 'enc_layers', 'dec_layers',
                                      'dropout', 'glyph_encoder', 'num_examples', 'legacy_generator_layout',
                                      'query_position')},
        'manifest_sha256': st['manifest_sha256'],
        'source_checkpoint': VATR_CKPT,
        'source_sha256': sha256(src),
        'G': st['model']['G'],
    }
    dst = PKG / 'vatrpp/weights/vatrpp_G_step100000.pth'
    torch.save(out, dst)
    (PKG / 'vatrpp/config/model_config.json').write_text(json.dumps(
        {k: v for k, v in out.items() if k != 'G'}, ensure_ascii=False, indent=1))
    report['vatrpp'] = {'source': VATR_CKPT, 'source_sha256': out['source_sha256'], 'exported': dst.name,
                        'exported_sha256': sha256(dst)}
    del st, out

    # PartScribe ----------------------------------------------------------
    src = a.repo / PS_CKPT
    digest = sha256(src)
    assert digest == PS_SHA, f'{src} does not match final_v3_350k.json'
    st = torch.load(src, map_location='cpu', weights_only=False)
    out = {
        'format': 'partscribe-ema-v1',
        'step': int(st['step']),
        'config': st['meta']['config'],
        'meta': st['meta'],
        'source_checkpoint': PS_CKPT,
        'source_sha256': digest,
        'ema': st['ema'],
    }
    dst = PKG / 'partscribe/weights/partscribe_nfd_v3_350k_ema.pt'
    torch.save(out, dst)
    (PKG / 'partscribe/config/model_config.json').write_text(json.dumps(
        {k: v for k, v in out.items() if k not in ('ema',)}, ensure_ascii=False, indent=1, default=str))
    vae = PKG / 'partscribe/weights/vae_vn32.pt'
    report['partscribe'] = {'source': PS_CKPT, 'source_sha256': digest, 'step': out['step'], 'exported': dst.name,
                            'exported_sha256': sha256(dst), 'vae_source': 'PartScribe/runs/vae_vn32/final.pt',
                            'vae_sha256': sha256(vae)}
    (PKG / 'tools/export_report.json').write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))


if __name__ == '__main__':
    main()
