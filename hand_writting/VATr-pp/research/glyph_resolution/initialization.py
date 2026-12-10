"""Strict shared-state transfer with a seed-matched fresh or aligned glyph encoder."""
import hashlib
import torch

PREFIX = 'query_embed.'
PROJECTION = {'query_embed.linear.weight', 'query_embed.linear.bias'}


def glyph_keys(state):
    return {k for k in state if k.startswith(PREFIX)}


def reset_glyph_encoder(module, seed):
    """Seeded re-initialization of every parameterized layer in the glyph encoder."""
    first = next(module.parameters())
    devices = [first.device.index] if first.is_cuda else []
    with torch.random.fork_rng(devices=devices):
        torch.manual_seed(seed)
        for layer in module.modules():
            if layer is not module and hasattr(layer, 'reset_parameters'):
                layer.reset_parameters()


def load_shared_generator(generator, source, seed, glyph_init=None):
    """Load every non-glyph tensor strictly; reset, then optionally load an aligned glyph encoder.

    glyph_init: state dict of generator.query_embed (keys without the prefix), e.g. from align.py.
    """
    shared = {k: v for k, v in source.items() if k not in glyph_keys(source)}
    own = generator.state_dict()
    own_glyph = glyph_keys(own)
    if set(own)-own_glyph != set(shared):
        raise ValueError('Source and target must differ only at the glyph encoder')
    # load_state_dict still rejects every incompatible shared tensor shape.
    missing, unexpected = generator.load_state_dict(shared, strict=False)
    if set(missing) != own_glyph or unexpected:
        raise ValueError('Incomplete shared generator checkpoint')
    reset_glyph_encoder(generator.query_embed, seed)
    policy = 'Strict shared G weights; glyph encoder reset with seed'
    if glyph_init is not None:
        generator.query_embed.load_state_dict(glyph_init, strict=True)
        policy += '; then aligned glyph encoder loaded strictly'
    generator.query_embed._table_cache = None
    return dict(policy=policy+'; fresh optimizer', seed=seed, **projection_stats(generator))


def encoder_digest(module):
    digest = hashlib.sha256()
    for key, value in sorted(module.state_dict().items()):
        digest.update(key.encode())
        digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


@torch.no_grad()
def projection_stats(generator):
    module = generator.query_embed
    inputs = module.symbols_repr[1:]
    embedding = module.embedding_table()[1:]
    encoder = [p for p in module.parameters()]
    return dict(projection_sha256=encoder_digest(module), encoder=module.projection_type,
                input_shape=list(inputs.shape),
                input_min=float(inputs.min()), input_max=float(inputs.max()), input_mean=float(inputs.mean()),
                input_norm_mean=float(inputs.norm(dim=-1).mean()), embedding_norm_mean=float(embedding.norm(dim=-1).mean()),
                projection_parameters=sum(p.numel() for p in encoder),
                trainable_parameters=sum(p.numel() for p in generator.parameters() if p.requires_grad),
                total_parameters=sum(p.numel() for p in generator.parameters()))


def seed_stream(seed, step, phase):
    """Image-dependent crop RNG must not advance future batch/prompt streams."""
    return int.from_bytes(hashlib.sha256(f'{seed}:{step}:{phase}'.encode()).digest()[:4], 'big')
