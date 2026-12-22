"""Separate presentation and TCR-facing pooling.

`ContactPooling` pools the peptide x MHC interaction block of Z under learned
contact weights -> r_bind. `ExposurePooling` pools peptide tokens under predicted
solvent exposure -> r_surface. Both also return their raw per-cell or
per-residue logits.
"""
from __future__ import annotations

import torch
import torch.nn as nn

from .pair_repr import N_PEP


class ContactPooling(nn.Module):
    """Contact-weighted pool over the peptide x MHC block of Z -> r_bind (B, d_out).

    `value` selects what the contact weights are applied to, independently of what
    computes them:

      "z"    pool the pair tensor itself
      "s"    pool the trunk's peptide token states (d_tok, post-projection)
      "h"    pool the raw peptide language-model states (d_raw, pre-projection)
      "both" z + s
      "zh"   z + h

    The returned `contact_logits` come from Z in every mode.
    """
    MODES = ("z", "s", "h", "both", "zh")

    def __init__(self, d_z: int, d_out: int, value: str = "z", d_tok: int | None = None,
                 d_raw: int | None = None):
        super().__init__()
        if value not in self.MODES:
            raise ValueError(f"contact value mode {value!r} not in {'|'.join(self.MODES)}")
        if value in ("s", "both") and d_tok is None:
            raise ValueError(f"contact value {value!r} needs d_tok")
        if value in ("h", "zh") and d_raw is None:
            raise ValueError(f"contact value {value!r} needs d_raw")
        self.norm = nn.LayerNorm(d_z)
        self.score = nn.Linear(d_z, 1)
        self.mode = value
        self.value = nn.Linear(d_z, d_out) if value in ("z", "both", "zh") else None
        self.value_s = nn.Sequential(nn.LayerNorm(d_tok), nn.Linear(d_tok, d_out)) \
            if value in ("s", "both") else None
        self.value_h = nn.Sequential(nn.LayerNorm(d_raw), nn.Linear(d_raw, d_out)) \
            if value in ("h", "zh") else None

    def forward(self, z: torch.Tensor, pep_mask: torch.Tensor, s: torch.Tensor | None = None,
                h: torch.Tensor | None = None):
        """z: (B, N_TOK, N_TOK, d_z); pep_mask: (B, N_PEP); s: (B, N_TOK, d_tok);
        h: (B, N_PEP, d_raw) raw language-model states. Extras are used only if the mode needs them.

        Returns (r_bind (B, d_out), contact_logits (B, N_PEP, N_MHC)).
        """
        block = self.norm(z[:, :N_PEP, N_PEP:, :])                 # (B, N_PEP, N_MHC, d_z)
        logits = self.score(block).squeeze(-1)                     # (B, N_PEP, N_MHC)
        valid = pep_mask.bool().unsqueeze(-1).expand_as(logits)    # MHC side is always valid
        B = logits.size(0)
        attn = torch.softmax(logits.masked_fill(~valid, float("-inf")).reshape(B, -1), dim=-1)
        attn = torch.nan_to_num(attn, nan=0.0).view_as(logits)     # guard an all-masked row
        r_bind = 0
        if self.value is not None:
            r_bind = r_bind + (attn.unsqueeze(-1) * self.value(block)).sum(dim=(1, 2))
        # attn.sum(dim=2) marginalises the contact map over the groove, giving each
        # peptide residue its total contact mass as a weight.
        if self.value_s is not None:
            if s is None:
                raise ValueError(f"contact value {self.mode!r} needs the token states")
            r_bind = r_bind + (attn.sum(dim=2).unsqueeze(-1)
                               * self.value_s(s[:, :N_PEP, :])).sum(dim=1)
        if self.value_h is not None:
            if h is None:
                raise ValueError(f"contact value {self.mode!r} needs the raw states")
            r_bind = r_bind + (attn.sum(dim=2).unsqueeze(-1)
                               * self.value_h(h[:, :N_PEP, :])).sum(dim=1)
        return r_bind, logits


class ExposurePooling(nn.Module):
    """Exposure-weighted pool over peptide tokens -> r_surface (B, d_out).

    The attention weights are a predicted per-residue solvent exposure.
    """

    def __init__(self, d_tok: int, d_z: int, d_out: int):
        super().__init__()
        self.norm = nn.LayerNorm(d_tok)
        self.pair_summary = nn.Sequential(nn.LayerNorm(d_z), nn.Linear(d_z, d_tok))
        self.exposure = nn.Sequential(nn.Linear(d_tok, d_tok // 2), nn.GELU(),
                                      nn.Linear(d_tok // 2, 1))
        self.value = nn.Linear(d_tok, d_out)

    def forward(self, s: torch.Tensor, z: torch.Tensor, pep_mask: torch.Tensor):
        """Returns (r_surface (B, d_out), exposure_logits (B, N_PEP))."""
        pep = self.norm(s[:, :N_PEP, :])                                    # (B, N_PEP, d_tok)
        # each residue's summary of how it sits against the groove
        contact_ctx = self.pair_summary(z[:, :N_PEP, N_PEP:, :].mean(dim=2))
        logits = self.exposure(pep + contact_ctx).squeeze(-1)                # (B, N_PEP)

        attn = torch.softmax(logits.masked_fill(~pep_mask.bool(), float("-inf")), dim=-1)
        attn = torch.nan_to_num(attn, nan=0.0)
        r_surface = (attn.unsqueeze(-1) * self.value(pep)).sum(dim=1)
        return r_surface, logits
