"""Peptide metadata channel and pair-tensor initialisation.

`PosMeta` builds dual N-/C-terminal positional encodings plus length and
mutation-site channels for the peptide. `PairInit` builds the pair tensor Z over
the combined pMHC token graph -- N_PEP peptide residues followed by N_MHC groove
residues -- as a sum of projected single-token and low-rank pairwise terms.
"""
from __future__ import annotations

import torch
import torch.nn as nn

N_PEP = 14   # iPepFound max peptide length (residues, CLS excluded)
N_MHC = 34   # NetMHCpan pseudo-sequence length
N_TOK = N_PEP + N_MHC
MIN_LEN = 8


class PosMeta(nn.Module):
    """(B, N_PEP, d) additive peptide metadata: e_N, e_C, i/(L-1), e_len, e_mut."""

    def __init__(self, d: int, use_mutation: bool = True):
        super().__init__()
        self.emb_n = nn.Embedding(N_PEP, d)
        self.emb_c = nn.Embedding(N_PEP, d)
        self.emb_len = nn.Embedding(N_PEP + 1, d)
        self.emb_mut = nn.Embedding(2, d) if use_mutation else None
        self.frac = nn.Linear(1, d)
        self.use_mutation = use_mutation
        self.register_buffer("_idx", torch.arange(N_PEP), persistent=False)

    def forward(self, lengths: torch.Tensor, mut_pos: torch.Tensor | None = None) -> torch.Tensor:
        B = lengths.size(0)
        i = self._idx.unsqueeze(0).expand(B, -1)                      # (B, N_PEP)
        L = lengths.clamp(min=MIN_LEN, max=N_PEP).unsqueeze(1)        # (B, 1)

        from_c = (L - 1 - i).clamp(0, N_PEP - 1)                      # distance to C-terminus
        frac = (i.float() / (L - 1).clamp(min=1).float()).clamp(0, 1)

        out = (self.emb_n(i) + self.emb_c(from_c)
               + self.emb_len(L.squeeze(1)).unsqueeze(1)
               + self.frac(frac.unsqueeze(-1)))
        if self.use_mutation and self.emb_mut is not None:
            # mut_pos < 0 means "no known mutation site" -> the all-zero channel
            is_mut = torch.zeros_like(i)
            if mut_pos is not None:
                valid = mut_pos >= 0
                is_mut = (i == mut_pos.unsqueeze(1)) & valid.unsqueeze(1)
            out = out + self.emb_mut(is_mut.long())
        return out


def _pair_priors() -> tuple[torch.Tensor, torch.Tensor]:
    """Static (N_TOK, N_TOK) index tensors: token-type pair, and relative-position bucket.

    Relative position is only defined inside the peptide; MHC-side and cross pairs
    share a single "not applicable" bucket.
    """
    is_mhc = torch.zeros(N_TOK, dtype=torch.long)
    is_mhc[N_PEP:] = 1
    type_idx = is_mhc.unsqueeze(1) * 2 + is_mhc.unsqueeze(0)          # 0..3

    idx = torch.arange(N_TOK)
    rel = (idx.unsqueeze(1) - idx.unsqueeze(0)).clamp(-(N_PEP - 1), N_PEP - 1) + (N_PEP - 1)
    both_pep = (is_mhc.unsqueeze(1) == 0) & (is_mhc.unsqueeze(0) == 0)
    rel = torch.where(both_pep, rel, torch.full_like(rel, 2 * N_PEP - 1))  # last = N/A
    return type_idx, rel


class PairInit(nn.Module):
    """Initialise Z (B, N_TOK, N_TOK, d_z) from the 48 pMHC token features."""

    N_TYPES = 4
    N_REL = 2 * N_PEP          # 27 signed offsets + 1 "not applicable"

    def __init__(self, d_tok: int, d_z: int, rank: int = 32):
        super().__init__()
        self.lin_i = nn.Linear(d_tok, d_z)
        self.lin_j = nn.Linear(d_tok, d_z)
        # low-rank factors for the multiplicative and absolute-difference terms
        self.prod_a = nn.Linear(d_tok, rank, bias=False)
        self.prod_b = nn.Linear(d_tok, rank, bias=False)
        self.prod_out = nn.Linear(rank, d_z)
        self.diff_a = nn.Linear(d_tok, rank, bias=False)
        self.diff_b = nn.Linear(d_tok, rank, bias=False)
        self.diff_out = nn.Linear(rank, d_z)

        self.type_emb = nn.Embedding(self.N_TYPES, d_z)
        self.rel_emb = nn.Embedding(self.N_REL, d_z)
        type_idx, rel_idx = _pair_priors()
        self.register_buffer("type_idx", type_idx, persistent=False)
        self.register_buffer("rel_idx", rel_idx, persistent=False)
        self.norm = nn.LayerNorm(d_z)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        a, b = self.prod_a(tokens), self.prod_b(tokens)               # (B, N, r)
        prod = self.prod_out(a.unsqueeze(2) * b.unsqueeze(1))         # (B, N, N, d_z)
        da, db = self.diff_a(tokens), self.diff_b(tokens)
        diff = self.diff_out((da.unsqueeze(2) - db.unsqueeze(1)).abs())

        z = (self.lin_i(tokens).unsqueeze(2) + self.lin_j(tokens).unsqueeze(1)
             + prod + diff
             + self.type_emb(self.type_idx) + self.rel_emb(self.rel_idx))
        return self.norm(z)
