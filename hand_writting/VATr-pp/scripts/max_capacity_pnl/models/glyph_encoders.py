"""Spatial glyph encoders for the content query (plan 261117_plan_03, section 2)."""
import torch
from torch import nn


def group_norm(channels):
    return nn.GroupNorm(min(8, channels), channels)


class ResBlockDown(nn.Module):
    def __init__(self, cin, cout):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(cin, cout, 3, stride=2, padding=1, bias=False), group_norm(cout), nn.SiLU(),
            nn.Conv2d(cout, cout, 3, padding=1, bias=False), group_norm(cout))
        self.skip = nn.Sequential(nn.Conv2d(cin, cout, 1, stride=2, bias=False), group_norm(cout))
        self.act = nn.SiLU()

    def forward(self, x):
        return self.act(self.body(x) + self.skip(x))


class GlyphCNN(nn.Module):
    """CoordConv + stride-1 stem + 4 ResBlockDown + position-preserving flatten head.

    GroupNorm keeps every glyph embedding independent of which other glyphs share the
    batch, so embedding only the unique characters of a minibatch is exact.
    """

    def __init__(self, out_dim=512, side=128, widths=(32, 64, 128, 256, 256), head_channels=32):
        super().__init__()
        if side % 16:
            raise ValueError('GlyphCNN needs a side divisible by 16')
        self.side = side
        ys, xs = torch.meshgrid(torch.linspace(-1, 1, side), torch.linspace(-1, 1, side), indexing='ij')
        self.register_buffer('coords', torch.stack([xs, ys])[None], persistent=False)
        stem = widths[0]
        self.stem = nn.Sequential(
            nn.Conv2d(3, stem, 3, padding=1, bias=False), group_norm(stem), nn.SiLU(),
            nn.Conv2d(stem, stem, 3, padding=1, bias=False), group_norm(stem), nn.SiLU())
        self.stages = nn.Sequential(*[ResBlockDown(a, b) for a, b in zip(widths[:-1], widths[1:])])
        self.reduce = nn.Sequential(nn.Conv2d(widths[-1], head_channels, 1, bias=False), group_norm(head_channels), nn.SiLU())
        final = side // 16
        self.head = nn.Linear(head_channels*final*final, out_dim)

    def forward(self, glyphs):
        """glyphs: (N, 1, side, side), ink=1/background=0 -> (N, out_dim)."""
        x = torch.cat([glyphs, self.coords.expand(glyphs.shape[0], -1, -1, -1)], 1)
        x = self.reduce(self.stages(self.stem(x)))
        return self.head(x.flatten(1))


def parameter_count(module):
    return sum(p.numel() for p in module.parameters())
