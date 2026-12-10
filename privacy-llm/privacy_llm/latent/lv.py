"""LatentVault v1 (docs/LATENTVAULT_SPEC.md §3, PLAN §5): task-conditioned discrete channel client -> cloud.

client:  z_s = encoder(S, X)                       (any module producing (B, d) features)
         z_a = B diag(m_T) B^T z_s                 task-conditioned low-rank projection (B orthonormal)
         k   = VQ_T(z_a) in {0..K-1}               per-task codebook; Gumbel straight-through when training
         [k' = K-RR_eps(k)]                        optional local DP on the index
cloud:   E_T[k] -> m soft tokens prepended to the redacted query embeddings of a frozen causal LM.
loss:    L_task (CE of the authorized answer) + lam * H_hat(k | A, T) from soft assignments (Proposition 2:
         for a deterministic code H(k|A,C) IS the excess leakage, so the privacy term needs no adversary).
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class TaskProjection(nn.Module):
    def __init__(self, d: int, r: int, n_tasks: int):
        super().__init__()
        self.basis = nn.utils.parametrizations.orthogonal(nn.Linear(r, d, bias=False))  # weight (d, r), orthonormal cols
        self.gate = nn.Embedding(n_tasks, r)
        nn.init.zeros_(self.gate.weight)

    def forward(self, z: torch.Tensor, task: torch.Tensor) -> torch.Tensor:
        Bm = self.basis.weight                      # (d, r)
        m = torch.sigmoid(self.gate(task))          # (B, r)
        return ((z @ Bm) * m) @ Bm.T                 # B diag(m) B^T z


class TaskVQ(nn.Module):
    """Per-task codebook of K codes; distances -> logits -> (soft probs, hard index, straight-through code)."""

    def __init__(self, n_tasks: int, K: int, d: int, tau: float = 1.0):
        super().__init__()
        self.K, self.tau = K, tau
        self.codes = nn.Parameter(torch.randn(n_tasks, K, d) / math.sqrt(d))

    def forward(self, z: torch.Tensor, task: torch.Tensor, hard: bool = True):
        C = self.codes[task]                                     # (B, K, d)
        logits = -((z.unsqueeze(1) - C) ** 2).sum(-1)            # (B, K)
        probs = F.softmax(logits / self.tau, dim=-1)
        if self.training:
            onehot = F.gumbel_softmax(logits, tau=self.tau, hard=hard)
        else:
            onehot = F.one_hot(logits.argmax(-1), self.K).to(z.dtype)
        return onehot, probs, logits.argmax(-1)


def kary_rr(index: torch.Tensor, K: int, eps: float, generator: torch.Generator | None = None) -> torch.Tensor:
    """K-ary randomized response: keep with prob e^eps/(e^eps+K-1), else a uniform other code. eps-LDP."""
    if K == 1 or math.isinf(eps):
        return index
    p_keep = math.exp(eps) / (math.exp(eps) + K - 1)
    u = torch.rand(index.shape, generator=generator, device=index.device)
    other = torch.randint(0, K - 1, index.shape, generator=generator, device=index.device)
    other = other + (other >= index).long()                      # uniform over the K-1 other codes
    return torch.where(u < p_keep, index, other)


def soft_conditional_entropy(probs: torch.Tensor, groups: torch.Tensor) -> torch.Tensor:
    """H_hat(Z | A) in bits from soft assignments: sum_a p(a) H(mean_{i in a} probs_i). Differentiable."""
    h, n = probs.new_zeros(()), probs.shape[0]
    for g in groups.unique():
        mask = groups == g
        p = probs[mask].mean(0).clamp_min(1e-12)
        h = h + mask.sum() / n * -(p * p.log2()).sum()
    return h


class SoftTokenInjector(nn.Module):
    """(task, code one-hot) -> m soft tokens in the cloud LM's embedding space."""

    def __init__(self, n_tasks: int, K: int, m: int, d_model: int):
        super().__init__()
        self.m, self.d_model = m, d_model
        self.table = nn.Parameter(torch.zeros(n_tasks, K, m * d_model))
        nn.init.normal_(self.table, std=0.02)

    def forward(self, onehot: torch.Tensor, task: torch.Tensor) -> torch.Tensor:
        emb = torch.einsum("bk,bkd->bd", onehot, self.table[task])  # straight-through keeps gradients
        return emb.view(-1, self.m, self.d_model)


def prepend_soft_tokens(lm, soft: torch.Tensor, input_ids: torch.Tensor, attention_mask: torch.Tensor,
                        labels: torch.Tensor | None = None):
    """Run a (frozen) HF causal LM on [soft tokens ; input_ids]; labels for soft positions are ignored."""
    emb = lm.get_input_embeddings()(input_ids)
    inputs = torch.cat([soft.to(emb.dtype), emb], dim=1)
    mask = torch.cat([attention_mask.new_ones(soft.shape[:2]), attention_mask], dim=1)
    if labels is not None:
        labels = torch.cat([labels.new_full(soft.shape[:2], -100), labels], dim=1)
    return lm(inputs_embeds=inputs, attention_mask=mask, labels=labels)


class LatentVault(nn.Module):
    def __init__(self, d_in: int, r: int, n_tasks: int, K: int, m: int, d_model: int, tau: float = 1.0):
        super().__init__()
        self.proj = TaskProjection(d_in, r, n_tasks)
        self.vq = TaskVQ(n_tasks, K, d_in, tau)
        self.inject = SoftTokenInjector(n_tasks, K, m, d_model)
        self.K = K

    def client(self, z_s: torch.Tensor, task: torch.Tensor, rr_eps: float = float("inf")):
        onehot, probs, index = self.vq(self.proj(z_s, task), task)
        if not self.training and not math.isinf(rr_eps):
            index = kary_rr(index, self.K, rr_eps)
            onehot = F.one_hot(index, self.K).to(onehot.dtype)
        return onehot, probs, index

    def loss(self, lm, z_s, task, input_ids, attention_mask, labels, authorized, lam: float):
        onehot, probs, index = self.client(z_s, task)
        out = prepend_soft_tokens(lm, self.inject(onehot, task), input_ids, attention_mask, labels)
        h = soft_conditional_entropy(probs, authorized * 1000 + task)  # group by (A, T)
        return out.loss + lam * h, {"task_loss": out.loss.item(), "H_soft_bits": h.item()}
