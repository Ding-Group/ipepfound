"""Inference head for the five iPepFoundIMM checkpoints."""
import torch
from torch import nn

from src.models.pair.pair_repr import N_MHC
from .trunk import PairTrunkPool


class PepMHCHead(nn.Module):
    """Return one immunogenicity logit per peptide–MHC pair."""

    def __init__(self, d_pep: int, d_tok: int, d_mhc_res: int = 5):
        super().__init__()
        trunk = PairTrunkPool(d_pep, d_tok, d_mhc_res)
        self.pool = nn.ModuleDict({"trunk": trunk})
        width = trunk.out_dim + N_MHC * d_mhc_res
        self.feature_norm = nn.LayerNorm(width)
        self.head = nn.Sequential(
            nn.Linear(width, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Identity(),  # The final projection is stored as head.4 in the checkpoints.
            nn.Linear(128, 1),
        )

    def forward(self, states: torch.Tensor, mask: torch.Tensor, mhc: torch.Tensor) -> torch.Tensor:
        pooled = self.pool["trunk"](states.float(), mask, mhc)
        features = torch.cat((pooled, mhc.flatten(1)), dim=-1)
        return self.head(self.feature_norm(features)).squeeze(-1)
