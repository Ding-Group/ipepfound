"""Pairformer pooling for the immunogenicity ensemble."""
import torch
from torch import nn

from src.models.pair.pair_repr import N_MHC, N_PEP, PairInit, PosMeta
from src.models.pair.pairformer import PairformerTrunk
from src.models.pair.pooling import ContactPooling, ExposurePooling


class PairTrunkPool(nn.Module):
    """Combine contact and exposure features for each peptide–MHC pair."""

    def __init__(self, d_pep: int, d_tok: int, d_mhc_res: int):
        super().__init__()
        d_z, d_out = 32, 128
        self.proj_pep = nn.Linear(d_pep, d_tok)
        self.proj_mhc = nn.Linear(d_mhc_res, d_tok)
        self.meta = PosMeta(d_tok, use_mutation=False)
        self.pair_init = PairInit(d_tok, d_z)
        self.trunk = PairformerTrunk(d_tok, d_z, n_blocks=2)
        self.contact = ContactPooling(d_z, d_out)
        self.exposure = ExposurePooling(d_tok, d_z, d_out)
        self.out_dim = 2 * d_out

    def forward(self, states: torch.Tensor, mask: torch.Tensor, mhc: torch.Tensor) -> torch.Tensor:
        # Position zero is the backbone's CLS token.
        pep_mask = mask[:, 1:1 + N_PEP]
        pep = self.proj_pep(states[:, 1:1 + N_PEP])
        pep = pep + self.meta(pep_mask.sum(1).long())
        tokens = torch.cat((pep, self.proj_mhc(mhc)), dim=1)
        token_mask = torch.cat((pep_mask, pep_mask.new_ones(len(pep_mask), N_MHC)), dim=1)
        s, z = self.trunk(tokens, self.pair_init(tokens), token_mask)
        binding, _ = self.contact(z, pep_mask)
        surface, _ = self.exposure(s, z, pep_mask)
        return torch.cat((binding, surface), dim=-1)
