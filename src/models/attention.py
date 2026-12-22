"""
Residue-level cross-attention between peptide and MHC sequences, plus masked
pooling of a sequence to a fixed-size representation.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, Optional


class CrossAttention(nn.Module):
    """Cross-attention between peptide and MHC sequences."""

    def __init__(
        self,
        peptide_dim: int,
        mhc_dim: int,
        num_heads: int = 4,
        dropout: float = 0.1,
        bidirectional: bool = True
    ):
        """
        Initialize cross-attention module.

        Args:
            peptide_dim: Dimension of peptide embeddings
            mhc_dim: Dimension of MHC embeddings
            num_heads: Number of attention heads
            dropout: Dropout rate
            bidirectional: If True, attend both pep→mhc and mhc→pep
        """
        super().__init__()

        self.peptide_dim = peptide_dim
        self.mhc_dim = mhc_dim
        self.num_heads = num_heads
        self.bidirectional = bidirectional

        if peptide_dim != mhc_dim:
            self.peptide_proj = nn.Linear(peptide_dim, mhc_dim)
            self.working_dim = mhc_dim
        else:
            self.peptide_proj = None
            self.working_dim = peptide_dim

        assert self.working_dim % num_heads == 0, \
            f"working_dim ({self.working_dim}) must be divisible by num_heads ({num_heads})"

        self.head_dim = self.working_dim // num_heads

        self.pep_query = nn.Linear(self.working_dim, self.working_dim)
        self.mhc_key = nn.Linear(self.working_dim, self.working_dim)
        self.mhc_value = nn.Linear(self.working_dim, self.working_dim)

        if bidirectional:
            self.mhc_query = nn.Linear(self.working_dim, self.working_dim)
            self.pep_key = nn.Linear(self.working_dim, self.working_dim)
            self.pep_value = nn.Linear(self.working_dim, self.working_dim)

        self.pep_out = nn.Linear(self.working_dim, self.working_dim)
        if bidirectional:
            self.mhc_out = nn.Linear(self.working_dim, self.working_dim)

        self.dropout = nn.Dropout(dropout)
        self.layer_norm_pep = nn.LayerNorm(self.working_dim)
        if bidirectional:
            self.layer_norm_mhc = nn.LayerNorm(self.working_dim)

        self.scale = self.head_dim ** -0.5

    def _split_heads(self, x: torch.Tensor) -> torch.Tensor:
        """
        Split heads: (batch, seq_len, dim) -> (batch, num_heads, seq_len, head_dim)
        """
        batch_size, seq_len, dim = x.size()
        x = x.view(batch_size, seq_len, self.num_heads, self.head_dim)
        return x.transpose(1, 2)  # (batch, num_heads, seq_len, head_dim)

    def _combine_heads(self, x: torch.Tensor) -> torch.Tensor:
        """
        Combine heads: (batch, num_heads, seq_len, head_dim) -> (batch, seq_len, dim)
        """
        batch_size, num_heads, seq_len, head_dim = x.size()
        x = x.transpose(1, 2)  # (batch, seq_len, num_heads, head_dim)
        return x.contiguous().view(batch_size, seq_len, num_heads * head_dim)

    def _attend(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Compute scaled dot-product attention.

        Args:
            query: (batch, num_heads, query_len, head_dim)
            key: (batch, num_heads, key_len, head_dim)
            value: (batch, num_heads, key_len, head_dim)
            mask: (batch, key_len) - True where valid, False where padding

        Returns:
            attended: (batch, num_heads, query_len, head_dim)
        """
        scores = torch.matmul(query, key.transpose(-2, -1)) * self.scale
        # (batch, num_heads, query_len, key_len)

        if mask is not None:
            # (batch, key_len) -> (batch, 1, 1, key_len)
            mask = mask.unsqueeze(1).unsqueeze(2)
            scores = scores.masked_fill(~mask.bool(), float('-inf'))

        attn_weights = F.softmax(scores, dim=-1)
        attn_weights = self.dropout(attn_weights)

        attended = torch.matmul(attn_weights, value)

        return attended

    def forward(
        self,
        pep_seq: torch.Tensor,
        mhc_seq: torch.Tensor,
        pep_mask: torch.Tensor,
        mhc_mask: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass with cross-attention.

        Args:
            pep_seq: (batch, pep_len, pep_dim)
            mhc_seq: (batch, mhc_len, mhc_dim)
            pep_mask: (batch, pep_len) - True where valid
            mhc_mask: (batch, mhc_len) - True where valid

        Returns:
            pep_attended: (batch, pep_len, working_dim)
            mhc_attended: (batch, mhc_len, working_dim)
        """
        if self.peptide_proj is not None:
            pep_seq = self.peptide_proj(pep_seq)

        pep_residual = pep_seq
        mhc_residual = mhc_seq

        pep_q = self._split_heads(self.pep_query(pep_seq))
        mhc_k = self._split_heads(self.mhc_key(mhc_seq))
        mhc_v = self._split_heads(self.mhc_value(mhc_seq))

        pep_attended = self._attend(pep_q, mhc_k, mhc_v, mask=mhc_mask)
        pep_attended = self._combine_heads(pep_attended)
        pep_attended = self.pep_out(pep_attended)
        pep_attended = self.dropout(pep_attended)
        pep_attended = self.layer_norm_pep(pep_attended + pep_residual)

        if self.bidirectional:
            mhc_q = self._split_heads(self.mhc_query(mhc_seq))
            pep_k = self._split_heads(self.pep_key(pep_seq))
            pep_v = self._split_heads(self.pep_value(pep_seq))

            mhc_attended = self._attend(mhc_q, pep_k, pep_v, mask=pep_mask)
            mhc_attended = self._combine_heads(mhc_attended)
            mhc_attended = self.mhc_out(mhc_attended)
            mhc_attended = self.dropout(mhc_attended)
            mhc_attended = self.layer_norm_mhc(mhc_attended + mhc_residual)
        else:
            mhc_attended = mhc_seq

        return pep_attended, mhc_attended


class SequencePooling(nn.Module):
    """Pool a sequence to a fixed-size vector, ignoring masked-out positions."""

    def __init__(
        self,
        input_dim: int,
        method: str = 'mean',
        attention_heads: int = 1
    ):
        """
        Initialize pooling module.

        Args:
            input_dim: Dimension of input sequences
            method: Pooling method - 'mean', 'max', 'attention', 'cls'
            attention_heads: Number of attention heads (for attention pooling)
        """
        super().__init__()

        self.method = method
        self.input_dim = input_dim

        if method == 'attention':
            self.attention = nn.Linear(input_dim, attention_heads)
            self.attention_heads = attention_heads
        elif method == 'cls':
            # No parameters: forward() simply takes the first token.
            pass

    def forward(
        self,
        seq: torch.Tensor,
        mask: torch.Tensor
    ) -> torch.Tensor:
        """
        Pool sequence to fixed-size vector.

        Args:
            seq: (batch, seq_len, dim)
            mask: (batch, seq_len) - True where valid

        Returns:
            pooled: (batch, dim) or (batch, attention_heads * dim) for attention
        """
        if self.method == 'mean':
            mask_expanded = mask.unsqueeze(-1).float()  # (batch, seq_len, 1)
            seq_masked = seq * mask_expanded
            sum_seq = seq_masked.sum(dim=1)  # (batch, dim)
            seq_lens = mask_expanded.sum(dim=1).clamp(min=1)  # (batch, 1)
            pooled = sum_seq / seq_lens

        elif self.method == 'max':
            mask_expanded = mask.unsqueeze(-1)  # (batch, seq_len, 1)
            seq_masked = seq.masked_fill(~mask_expanded, float('-inf'))
            pooled = seq_masked.max(dim=1)[0]  # (batch, dim)

        elif self.method == 'attention':
            attn_scores = self.attention(seq)  # (batch, seq_len, num_heads)

            mask_expanded = mask.unsqueeze(-1)  # (batch, seq_len, 1)
            attn_scores = attn_scores.masked_fill(~mask_expanded, float('-inf'))

            attn_weights = F.softmax(attn_scores, dim=1)  # (batch, seq_len, num_heads)

            seq_expanded = seq.unsqueeze(-1)  # (batch, seq_len, dim, 1)
            attn_expanded = attn_weights.unsqueeze(2)  # (batch, seq_len, 1, num_heads)

            weighted = seq_expanded * attn_expanded  # (batch, seq_len, dim, num_heads)
            pooled = weighted.sum(dim=1)  # (batch, dim, num_heads)
            pooled = pooled.view(pooled.size(0), -1)  # (batch, dim * num_heads)

        elif self.method == 'cls':
            pooled = seq[:, 0, :]  # (batch, dim)

        else:
            raise ValueError(f"Unknown pooling method: {self.method}")

        return pooled
