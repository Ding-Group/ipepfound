"""
Interaction modules for combining peptide and MHC representations.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List


class ConcatInteraction(nn.Module):
    """Simple concatenation followed by MLP."""

    def __init__(
        self,
        peptide_dim: int,
        mhc_dim: int,
        hidden_dims: List[int] = [256],
        dropout: float = 0.3,
        use_batch_norm: bool = True
    ):
        super().__init__()

        layers = []
        prev_dim = peptide_dim + mhc_dim

        for hidden_dim in hidden_dims:
            layers.append(nn.Linear(prev_dim, hidden_dim))
            if use_batch_norm:
                layers.append(nn.BatchNorm1d(hidden_dim))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(dropout))
            prev_dim = hidden_dim

        self.mlp = nn.Sequential(*layers) if layers else nn.Identity()
        self.output_dim = hidden_dims[-1] if hidden_dims else (peptide_dim + mhc_dim)

    def forward(self, peptide_rep: torch.Tensor, mhc_rep: torch.Tensor) -> torch.Tensor:
        """
        Args:
            peptide_rep: (batch_size, peptide_dim)
            mhc_rep: (batch_size, mhc_dim)

        Returns:
            (batch_size, output_dim)
        """
        x = torch.cat([peptide_rep, mhc_rep], dim=-1)
        return self.mlp(x)


class CrossAttentionInteraction(nn.Module):
    """Cross-attention between peptide and MHC."""

    def __init__(
        self,
        peptide_dim: int,
        mhc_dim: int,
        num_heads: int = 4,
        dropout: float = 0.1,
        hidden_dims: List[int] = [256],
        use_batch_norm: bool = True
    ):
        super().__init__()

        self.embed_dim = max(peptide_dim, mhc_dim)

        self.peptide_proj = nn.Linear(peptide_dim, self.embed_dim) if peptide_dim != self.embed_dim else None
        self.mhc_proj = nn.Linear(mhc_dim, self.embed_dim) if mhc_dim != self.embed_dim else None

        self.pep_to_mhc_attn = nn.MultiheadAttention(
            self.embed_dim, num_heads, dropout=dropout, batch_first=True
        )
        self.mhc_to_pep_attn = nn.MultiheadAttention(
            self.embed_dim, num_heads, dropout=dropout, batch_first=True
        )

        layers = []
        prev_dim = self.embed_dim * 2

        for hidden_dim in hidden_dims:
            layers.append(nn.Linear(prev_dim, hidden_dim))
            if use_batch_norm:
                layers.append(nn.BatchNorm1d(hidden_dim))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(dropout))
            prev_dim = hidden_dim

        self.mlp = nn.Sequential(*layers)
        self.output_dim = hidden_dims[-1]

    def forward(self, peptide_rep: torch.Tensor, mhc_rep: torch.Tensor) -> torch.Tensor:
        """
        Args:
            peptide_rep: (batch_size, peptide_dim)
            mhc_rep: (batch_size, mhc_dim)

        Returns:
            (batch_size, output_dim)
        """
        peptide_rep = peptide_rep.unsqueeze(1)  # (batch, 1, dim)
        mhc_rep = mhc_rep.unsqueeze(1)  # (batch, 1, dim)

        if self.peptide_proj is not None:
            peptide_rep = self.peptide_proj(peptide_rep)
        if self.mhc_proj is not None:
            mhc_rep = self.mhc_proj(mhc_rep)

        pep_attended, _ = self.pep_to_mhc_attn(
            peptide_rep, mhc_rep, mhc_rep
        )

        mhc_attended, _ = self.mhc_to_pep_attn(
            mhc_rep, peptide_rep, peptide_rep
        )

        pep_attended = pep_attended.squeeze(1)
        mhc_attended = mhc_attended.squeeze(1)

        x = torch.cat([pep_attended, mhc_attended], dim=-1)
        return self.mlp(x)


class BilinearInteraction(nn.Module):
    """Bilinear interaction between peptide and MHC."""

    def __init__(
        self,
        peptide_dim: int,
        mhc_dim: int,
        hidden_dims: List[int] = [256],
        dropout: float = 0.3,
        use_batch_norm: bool = True
    ):
        super().__init__()

        self.bilinear = nn.Bilinear(peptide_dim, mhc_dim, hidden_dims[0] if hidden_dims else 128)

        layers = []
        prev_dim = hidden_dims[0] if hidden_dims else 128

        for i, hidden_dim in enumerate(hidden_dims[1:] if len(hidden_dims) > 1 else []):
            layers.append(nn.Linear(prev_dim, hidden_dim))
            if use_batch_norm:
                layers.append(nn.BatchNorm1d(hidden_dim))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(dropout))
            prev_dim = hidden_dim

        self.mlp = nn.Sequential(*layers) if layers else nn.Identity()
        self.output_dim = prev_dim

    def forward(self, peptide_rep: torch.Tensor, mhc_rep: torch.Tensor) -> torch.Tensor:
        """
        Args:
            peptide_rep: (batch_size, peptide_dim)
            mhc_rep: (batch_size, mhc_dim)

        Returns:
            (batch_size, output_dim)
        """
        x = self.bilinear(peptide_rep, mhc_rep)
        x = F.relu(x)
        return self.mlp(x)


def get_interaction_module(
    interaction_type: str,
    peptide_dim: int,
    mhc_dim: int,
    config: dict
) -> nn.Module:
    """Factory function to get interaction module."""

    if interaction_type == "concat":
        return ConcatInteraction(
            peptide_dim=peptide_dim,
            mhc_dim=mhc_dim,
            hidden_dims=config.get('hidden_dims', [256]),
            dropout=config.get('dropout', 0.3),
            use_batch_norm=config.get('use_batch_norm', True)
        )

    elif interaction_type == "cross_attention":
        return CrossAttentionInteraction(
            peptide_dim=peptide_dim,
            mhc_dim=mhc_dim,
            num_heads=config.get('attention_heads', 4),
            dropout=config.get('attention_dropout', 0.1),
            hidden_dims=config.get('hidden_dims', [256]),
            use_batch_norm=config.get('use_batch_norm', True)
        )

    elif interaction_type == "bilinear":
        return BilinearInteraction(
            peptide_dim=peptide_dim,
            mhc_dim=mhc_dim,
            hidden_dims=config.get('hidden_dims', [256]),
            dropout=config.get('dropout', 0.3),
            use_batch_norm=config.get('use_batch_norm', True)
        )

    else:
        raise ValueError(f"Unknown interaction type: {interaction_type}")
