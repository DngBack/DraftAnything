"""Simple reference mixers + theory-derived gated delta-rule variants (trainable via fla kernels)."""
import math
import torch, torch.nn as nn, torch.nn.functional as F


class SDPAAttention(nn.Module):
    def __init__(self, d, H):
        super().__init__()
        self.H = H
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.o = nn.Linear(d, d, bias=False)

    def forward(self, x):
        B, T, D = x.shape
        q, k, v = self.qkv(x).view(B, T, 3, self.H, D // self.H).permute(2, 0, 3, 1, 4)
        o = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.o(o.transpose(1, 2).reshape(B, T, D))


class LinearAttn(nn.Module):
    """Hebbian fast weights: S_t = S_{t-1} + v_t k_t^T, l2-normalised q,k (quadratic form, T small)."""
    def __init__(self, d, H):
        super().__init__()
        self.H = H
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.o = nn.Linear(d, d, bias=False)

    def forward(self, x):
        B, T, D = x.shape
        q, k, v = self.qkv(x).view(B, T, 3, self.H, D // self.H).permute(2, 0, 3, 1, 4)
        q, k = F.normalize(q, dim=-1), F.normalize(k, dim=-1)
        A = (q @ k.transpose(-1, -2)).tril()
        o = A @ v
        return self.o(o.transpose(1, 2).reshape(B, T, D))


class GatedDelta(nn.Module):
    """Gated delta rule with pluggable key transform / gates.

    variant:
      'gdn'      : standard GDN (scalar data-dependent decay, sigmoid beta)
      'center'   : GDN + running-mean key centering before l2 norm
      'nodecay'  : DeltaNet-style (alpha = 1)
    """
    def __init__(self, d, H, variant="gdn", conv=4):
        super().__init__()
        self.H, self.hd, self.variant = H, d // H, variant
        self.q_proj = nn.Linear(d, d, bias=False)
        self.k_proj = nn.Linear(d, d, bias=False)
        self.v_proj = nn.Linear(d, d, bias=False)
        self.b_proj = nn.Linear(d, H, bias=True)
        self.a_proj = nn.Linear(d, H, bias=True)
        self.A_log = nn.Parameter(torch.log(torch.empty(H).uniform_(1, 16)))
        dt = torch.exp(torch.rand(H) * (math.log(0.1) - math.log(0.001)) + math.log(0.001))
        self.dt_bias = nn.Parameter(dt + torch.log(-torch.expm1(-dt)))
        self.conv = nn.Conv1d(3 * d, 3 * d, conv, groups=3 * d, padding=conv - 1)
        self.g_out = nn.Linear(d, d, bias=False)
        self.norm = nn.RMSNorm(self.hd)
        self.o = nn.Linear(d, d, bias=False)
        if variant == "center":
            self.c_proj = nn.Linear(d, H, bias=True)      # data-dependent centering rate
            nn.init.constant_(self.c_proj.bias, -2.0)

    def forward(self, x):
        from fla.ops.gated_delta_rule import chunk_gated_delta_rule
        B, T, D = x.shape
        qkv = torch.cat([self.q_proj(x), self.k_proj(x), self.v_proj(x)], -1)
        qkv = F.silu(self.conv(qkv.transpose(1, 2))[..., :T].transpose(1, 2))
        q, k, v = qkv.split(D, -1)
        q, k, v = (t.reshape(B, T, self.H, self.hd) for t in (q, k, v))
        if self.variant == "center":
            # causal running mean of keys with data-dependent EMA rate (computed as a scan in fp32)
            rate = torch.sigmoid(self.c_proj(x)).float()                   # [B,T,H]
            logw = torch.log1p(-rate.clamp(max=0.999))
            cum = torch.cumsum(logw, 1)                                    # log prod (1-rate)
            # m_t = sum_s rate_s prod_{s<u<=t}(1-rate_u) k_s  computed stably in chunks of exp space
            w = rate * torch.exp(-cum)                                     # may overflow for long T
            w = w.clamp(max=1e30)
            m = torch.cumsum(w[..., None] * k.float(), 1) * torch.exp(cum)[..., None]
            m_prev = torch.cat([torch.zeros_like(m[:, :1]), m[:, :-1]], 1)
            k = (k.float() - m_prev).to(k.dtype)
        q, k = F.normalize(q.float(), dim=-1), F.normalize(k.float(), dim=-1)
        beta = torch.sigmoid(self.b_proj(x)).float()
        if self.variant == "nodecay":
            g = torch.zeros_like(beta)
        else:
            g = -self.A_log.float().exp() * F.softplus(self.a_proj(x).float() + self.dt_bias)
        o, _ = chunk_gated_delta_rule(q=q.to(v.dtype), k=k.to(v.dtype), v=v, g=g, beta=beta.to(v.dtype),
                                      use_qk_l2norm_in_kernel=False)
        o = self.norm(o) * F.silu(self.g_out(x)).view(B, T, self.H, self.hd)
        return self.o(o.reshape(B, T, D))


def make_custom(kind, d, H, layer_idx):
    if kind == "custom_attn":
        return SDPAAttention(d, H)
    if kind == "custom_linear":
        return LinearAttn(d, H)
    if kind == "custom_gdn":
        return GatedDelta(d, H, "gdn")
    if kind == "custom_center":
        return GatedDelta(d, H, "center")
    if kind == "custom_nodecay":
        return GatedDelta(d, H, "nodecay")
    raise ValueError(kind)
