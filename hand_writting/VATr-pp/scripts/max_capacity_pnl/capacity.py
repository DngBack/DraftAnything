"""Explicit Net2Wider-style transfer for native pre-norm VATr++ 512 -> 1024.

Duplicate entire 64-dimensional attention heads, not coordinates within heads.
Extra pre-norm layers start as identities via zero residual output projections.
Dropout then breaks duplicated-unit symmetry during training.
"""
import re
import torch


@torch.no_grad()
def expand_generator(generator, source):
    if source['encoder.layers.0.self_attn.in_proj_weight'].shape != (1536, 512):
        raise ValueError('Expected native 512-dimensional parent')
    if source['encoder.layers.0.linear1.weight'].shape != (512, 512):
        raise ValueError('Expected native FFN512 parent')
    if len(generator.encoder.layers) < 3 or len(generator.decoder.layers) < 3:
        raise ValueError('Cannot shrink depth')
    target = generator.state_dict()
    record = {'exact_copy': [], 'widened': [], 'identity_layers': [],
              'policy': 'Duplicate heads/features, divide incoming duplicated contributions; zero outputs of appended pre-norm residual branches. Eval output equivalence required before launch.'}
    for key, own in target.items():
        if key == 'style_projection.weight':
            value = torch.eye(512, device=own.device).repeat(2, 1)
        else:
            match = re.match(r'(encoder|decoder)\.layers\.(\d+)\.(.*)', key)
            if match and int(match[2]) >= 3:
                # Keep independent random internal parameters; residual output=0.
                if match[3] in ('self_attn.out_proj.weight', 'self_attn.out_proj.bias',
                                'multihead_attn.out_proj.weight', 'multihead_attn.out_proj.bias',
                                'linear2.weight', 'linear2.bias'):
                    own.zero_()
                record['identity_layers'].append(key)
                continue
            if key not in source:
                raise ValueError('Unaccounted new state: '+key)
            src = source[key].to(own.device)
            if own.shape == src.shape:
                value = src
                record['exact_copy'].append(key)
            elif key.endswith('in_proj_weight'):
                value = torch.cat([part.repeat(2, 2)/2 for part in src.chunk(3, dim=0)], dim=0)
                record['widened'].append(key)
            elif key.endswith('in_proj_bias'):
                value = torch.cat([part.repeat(2) for part in src.chunk(3)], dim=0)
                record['widened'].append(key)
            elif key == 'query_embed.encoder.head.weight':
                value = src.repeat(2, 1)
                record['widened'].append(key)
            elif key == 'query_embed.encoder.head.bias':
                value = src.repeat(2)
                record['widened'].append(key)
            elif key == 'linear_q.weight':
                value = src.repeat(1, 2)/2
                record['widened'].append(key)
            elif key.startswith(('encoder.', 'decoder.')):
                if src.ndim == 2:
                    rows, cols = own.shape[0]//src.shape[0], own.shape[1]//src.shape[1]
                    value = src.repeat(rows, cols)/cols
                elif src.ndim == 1:
                    value = src.repeat(own.shape[0]//src.shape[0])
                else:
                    raise ValueError('Unsupported state: '+key)
                record['widened'].append(key)
            else:
                raise ValueError('Unaccounted shape change: '+key)
        if value.shape != own.shape:
            raise ValueError('Transfer shape mismatch: '+key)
        own.copy_(value)
    generator.load_state_dict(target, strict=True)
    generator.query_embed._table_cache = None
    record['parameters'] = sum(p.numel() for p in generator.parameters())
    return record
