"""Pairformer trunk over the pMHC token graph.

One block applies, in order: pair-biased token self-attention, a token transition,
an outer-product single->pair update, a triangle-multiplicative pair update, and
a pair transition. Recycling re-injects the previous (s, Z) through a normalised
residual, with gradients taken only through the final pass.
"""
from __future__ import annotations

import torch
import torch.nn as nn


class PairBiasedAttention(nn.Module):
    """Multi-head token self-attention whose logits are biased by the pair tensor."""

    def __init__(self, d_tok: int, d_z: int, n_heads: int = 4, dropout: float = 0.0):
        super().__init__()
        if d_tok % n_heads:
            raise ValueError(f"d_tok={d_tok} not divisible by n_heads={n_heads}")
        self.h, self.dk = n_heads, d_tok // n_heads
        self.norm = nn.LayerNorm(d_tok)
        self.qkv = nn.Linear(d_tok, 3 * d_tok, bias=False)
        self.bias = nn.Linear(d_z, n_heads, bias=False)
        self.gate = nn.Linear(d_tok, d_tok)
        self.out = nn.Linear(d_tok, d_tok)
        self.drop = nn.Dropout(dropout)

    def forward(self, s: torch.Tensor, z: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        B, N, _ = s.shape
        x = self.norm(s)
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        shape = (B, N, self.h, self.dk)
        q, k, v = (t.view(shape).transpose(1, 2) for t in (q, k, v))   # (B, h, N, dk)

        logits = q @ k.transpose(-2, -1) / self.dk ** 0.5              # (B, h, N, N)
        logits = logits + self.bias(z).permute(0, 3, 1, 2)
        logits = logits.masked_fill(~mask.bool()[:, None, None, :], float("-inf"))
        attn = self.drop(torch.softmax(logits, dim=-1))

        ctx = (attn @ v).transpose(1, 2).reshape(B, N, -1)
        return self.out(torch.sigmoid(self.gate(x)) * ctx)


class OuterProductUpdate(nn.Module):
    """Single -> pair update, factored through a rank-`rank` bottleneck."""

    def __init__(self, d_tok: int, d_z: int, rank: int = 32):
        super().__init__()
        self.norm = nn.LayerNorm(d_tok)
        self.a = nn.Linear(d_tok, rank, bias=False)
        self.b = nn.Linear(d_tok, rank, bias=False)
        self.out = nn.Linear(rank, d_z)

    def forward(self, s: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        x = self.norm(s) * mask.unsqueeze(-1)
        return self.out(self.a(x).unsqueeze(2) * self.b(x).unsqueeze(1))


class TriangleMultiplication(nn.Module):
    """Outgoing-edge triangle multiplicative update: Z_ij <- f(sum_k a_ik * b_jk)."""

    def __init__(self, d_z: int, d_hidden: int = 32):
        super().__init__()
        self.norm_in = nn.LayerNorm(d_z)
        self.lin_a, self.gate_a = nn.Linear(d_z, d_hidden), nn.Linear(d_z, d_hidden)
        self.lin_b, self.gate_b = nn.Linear(d_z, d_hidden), nn.Linear(d_z, d_hidden)
        self.norm_out = nn.LayerNorm(d_hidden)
        self.out = nn.Linear(d_hidden, d_z)
        self.gate_out = nn.Linear(d_z, d_z)

    def forward(self, z: torch.Tensor, pair_mask: torch.Tensor) -> torch.Tensor:
        x = self.norm_in(z)
        a = torch.sigmoid(self.gate_a(x)) * self.lin_a(x) * pair_mask
        b = torch.sigmoid(self.gate_b(x)) * self.lin_b(x) * pair_mask
        tri = torch.einsum("bikc,bjkc->bijc", a, b)
        return torch.sigmoid(self.gate_out(x)) * self.out(self.norm_out(tri))


class Transition(nn.Module):
    """Pre-norm feed-forward, used for both the token and pair states."""

    def __init__(self, d: int, expansion: int = 2):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(d), nn.Linear(d, expansion * d), nn.GELU(), nn.Linear(expansion * d, d)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class PairformerBlock(nn.Module):
    """One Pairformer block.

    With `update_pair=False`, Z stays at its initial value: it still biases
    attention and feeds the pooling, but is never revised.
    """

    def __init__(self, d_tok: int, d_z: int, n_heads: int = 4, rank: int = 32,
                 tri_hidden: int = 32, dropout: float = 0.0, use_triangle: bool = True,
                 update_pair: bool = True):
        super().__init__()
        self.attn = PairBiasedAttention(d_tok, d_z, n_heads, dropout)
        self.tok_ff = Transition(d_tok)
        self.update_pair = update_pair
        self.outer = OuterProductUpdate(d_tok, d_z, rank) if update_pair else None
        self.tri = TriangleMultiplication(d_z, tri_hidden) if (update_pair and use_triangle) else None
        self.pair_ff = Transition(d_z) if update_pair else None
        # pair -> single feedback: a mask-aware mean over each token's pair row
        self.pair_to_single = nn.Sequential(nn.LayerNorm(d_z), nn.Linear(d_z, d_tok))

    def forward(self, s, z, mask, pair_mask):
        s = s + self.attn(s, z, mask)
        s = s + self.tok_ff(s)
        if self.update_pair:
            z = z + self.outer(s, mask)
            if self.tri is not None:
                z = z + self.tri(z, pair_mask)
            z = z + self.pair_ff(z)
        denom = mask.sum(dim=1).clamp(min=1)[:, None, None]
        s = s + self.pair_to_single((z * pair_mask).sum(dim=2) / denom)
        return s, z


class PairformerTrunk(nn.Module):
    def __init__(self, d_tok: int, d_z: int, n_blocks: int = 4, n_heads: int = 4,
                 rank: int = 32, tri_hidden: int = 32, dropout: float = 0.0,
                 recycles: int = 0, use_triangle: bool = True, update_pair: bool = True):
        super().__init__()
        self.blocks = nn.ModuleList([
            PairformerBlock(d_tok, d_z, n_heads, rank, tri_hidden, dropout,
                            use_triangle, update_pair)
            for _ in range(n_blocks)
        ])
        self.recycles = recycles
        self.rec_s = nn.LayerNorm(d_tok)
        self.rec_z = nn.LayerNorm(d_z)

    def _pass(self, s, z, mask, pair_mask):
        for block in self.blocks:
            s, z = block(s, z, mask, pair_mask)
        return s, z

    def forward(self, s: torch.Tensor, z: torch.Tensor, mask: torch.Tensor):
        pair_mask = (mask.unsqueeze(2) * mask.unsqueeze(1)).unsqueeze(-1).to(z.dtype)
        s0, z0 = s, z
        for _ in range(self.recycles):
            with torch.no_grad():
                s, z = self._pass(s, z, mask, pair_mask)
            s, z = s0 + self.rec_s(s.detach()), z0 + self.rec_z(z.detach())
        s, z = self._pass(s, z, mask, pair_mask)
        return s, z * pair_mask
