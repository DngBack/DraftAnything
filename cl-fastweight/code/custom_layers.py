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
    """Gated delta rule family sharing all parameters except the forgetting mechanism.

    variant:
      'gdn'     : scalar data-dependent decay  (Gated DeltaNet)
      'nodecay' : alpha = 1                      (DeltaNet)
      'kda'     : per-channel decay from a learned low-rank map of x   (KDA-style)
      'sad'     : Subspace-Aligned Decay (ours): per-channel decay proportional to the
                  recent key energy  e_t = EMA(k_t * k_t)  so that only directions occupied by the
                  current segment are forgotten (Thm. 3: optimal forgetting is restricted to U_new).
    """
    def __init__(self, d, H, variant="gdn", conv=4, head_dim=None):
        super().__init__()
        self.H = H
        self.hd = head_dim or d // H
        self.variant = variant
        D = self.H * self.hd
        self.q_proj = nn.Linear(d, D, bias=False)
        self.k_proj = nn.Linear(d, D, bias=False)
        self.v_proj = nn.Linear(d, D, bias=False)
        self.b_proj = nn.Linear(d, H, bias=True)
        self.a_proj = nn.Linear(d, H, bias=True)
        self.A_log = nn.Parameter(torch.log(torch.empty(H).uniform_(1, 16)))
        dt = torch.exp(torch.rand(H) * (math.log(0.1) - math.log(0.001)) + math.log(0.001))
        self.dt_bias = nn.Parameter(dt + torch.log(-torch.expm1(-dt)))
        self.convs = nn.ModuleList([nn.Conv1d(D, D, conv, groups=D, padding=conv - 1) for _ in range(3)])
        self.g_out = nn.Linear(d, D, bias=False)
        self.norm = nn.RMSNorm(self.hd)
        self.o = nn.Linear(D, d, bias=False)
        if variant == "kda":
            self.f_proj = nn.Sequential(nn.Linear(d, self.hd, bias=False), nn.Linear(self.hd, D, bias=False))
        if variant == "sad":
            # per-head EMA rate of the key-energy tracker (init ~ 1/32)
            self.rho_logit = nn.Parameter(torch.full((H,), -3.4))

    def _conv(self, i, x, T):
        return F.silu(self.convs[i](x.transpose(1, 2))[..., :T].transpose(1, 2))

    def forward(self, x):
        from fla.ops.gated_delta_rule import chunk_gated_delta_rule
        from fla.ops.kda import chunk_kda
        B, T, _ = x.shape
        H, hd = self.H, self.hd
        q = self._conv(0, self.q_proj(x), T).reshape(B, T, H, hd)
        k = self._conv(1, self.k_proj(x), T).reshape(B, T, H, hd)
        v = self._conv(2, self.v_proj(x), T).reshape(B, T, H, hd)
        q, k = F.normalize(q.float(), dim=-1), F.normalize(k.float(), dim=-1)
        beta = torch.sigmoid(self.b_proj(x).float())
        # scalar log-decay (shared parametrisation): g = -A * softplus(a + dt_bias) <= 0
        gs = -self.A_log.float().exp() * F.softplus(self.a_proj(x).float() + self.dt_bias)
        dt = v.dtype
        if self.variant in ("gdn", "nodecay"):
            g = gs if self.variant == "gdn" else torch.zeros_like(gs)
            o, _ = chunk_gated_delta_rule(q=q.to(dt), k=k.to(dt), v=v, g=g, beta=beta.to(dt),
                                          use_qk_l2norm_in_kernel=False)
        else:
            if self.variant == "kda":
                w = torch.sigmoid(self.f_proj(x).float()).reshape(B, T, H, hd) * 2   # mean ~1
            else:  # sad
                from fla.ops.hgrn import fused_recurrent_hgrn
                rho = torch.sigmoid(self.rho_logit).float()                           # [H]
                xin = (k * k) * rho[None, None, :, None]                              # [B,T,H,hd]
                gl = torch.log1p(-rho)[None, None, :, None].expand_as(xin)
                e, _ = fused_recurrent_hgrn(xin.reshape(B, T, H * hd).contiguous(),
                                            gl.reshape(B, T, H * hd).contiguous())
                e = e.reshape(B, T, H, hd)
                w = hd * e / e.sum(-1, keepdim=True).clamp(min=1e-6)                  # mean 1 over channels
            g = gs[..., None] * w                                                     # per-channel log-decay
            o, _ = chunk_kda(q=q.to(dt), k=k.to(dt), v=v, g=g, beta=beta.to(dt), use_qk_l2norm_in_kernel=False)
        o = self.norm(o) * F.silu(self.g_out(x)).view(B, T, H, hd)
        return self.o(o.reshape(B, T, H * hd))


def make_custom(kind, d, H, layer_idx):
    if kind == "custom_attn":
        return SDPAAttention(d, H)
    if kind == "custom_linear":
        return LinearAttn(d, H)
    for v in ("gdn", "nodecay", "kda", "sad"):
        if kind == f"custom_{v}":
            import synth_train as ST
            return GatedDelta(d, H, v, head_dim=ST.HD or None)
    raise ValueError(kind)
