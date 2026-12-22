"""Sequence embedders that turn encoded sequences into fixed-size representations.

Each takes ``(B, L, input_dim)`` and an optional ``(B, L)`` boolean mask in which
True marks a valid position. Those with ``pool=True`` return ``(B, output_dim)``;
with ``pool=False`` the sequence axis is kept, giving ``(B, L, output_dim)``.
``get_embedder`` builds one by name.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Optional
import math


class MLPEmbedder(nn.Module):
    """Simple MLP embedder with optional global pooling."""

    def __init__(
        self,
        input_dim: int,
        hidden_dims: List[int] = [256, 128],
        dropout: float = 0.3,
        use_batch_norm: bool = True,
        pool: bool = True
    ):
        super().__init__()

        self.pool = pool

        layers = []
        prev_dim = input_dim

        for hidden_dim in hidden_dims:
            layers.append(nn.Linear(prev_dim, hidden_dim))
            if use_batch_norm:
                layers.append(nn.BatchNorm1d(hidden_dim))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(dropout))
            prev_dim = hidden_dim

        self.mlp = nn.Sequential(*layers)
        self.output_dim = hidden_dims[-1] if hidden_dims else input_dim

    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Args:
            x: (batch_size, seq_len, input_dim)
            mask: (batch_size, seq_len) boolean mask

        Returns:
            If pool=True: (batch_size, output_dim)
            If pool=False: (batch_size, seq_len, output_dim)
        """
        if self.pool:
            if mask is not None:
                mask_expanded = mask.unsqueeze(-1).float()
                x_masked = x * mask_expanded
                x_pooled = x_masked.sum(dim=1) / mask_expanded.sum(dim=1).clamp(min=1)
            else:
                x_pooled = x.mean(dim=1)

            return self.mlp(x_pooled)
        else:
            batch_size, seq_len, _ = x.shape
            x_flat = x.reshape(-1, x.size(-1))  # (B*L, D)
            x_out = self.mlp(x_flat)  # (B*L, output_dim)
            return x_out.reshape(batch_size, seq_len, -1)  # (B, L, output_dim)


class CNNEmbedder(nn.Module):
    """1D CNN embedder with multiple kernel sizes and optional pooling."""

    def __init__(
        self,
        input_dim: int,
        num_filters: int = 128,
        kernel_sizes: List[int] = [3, 5, 7],
        hidden_dims: List[int] = [256],
        dropout: float = 0.3,
        use_batch_norm: bool = True,
        pool: bool = True
    ):
        super().__init__()

        self.pool = pool

        self.convs = nn.ModuleList([
            nn.Conv1d(input_dim, num_filters, kernel_size=k, padding=k//2)
            for k in kernel_sizes
        ])

        self.batch_norms = nn.ModuleList([
            nn.BatchNorm1d(num_filters) for _ in kernel_sizes
        ]) if use_batch_norm else None

        mlp_input_dim = num_filters * len(kernel_sizes)
        layers = []
        prev_dim = mlp_input_dim

        for hidden_dim in hidden_dims:
            layers.append(nn.Linear(prev_dim, hidden_dim))
            if use_batch_norm:
                layers.append(nn.BatchNorm1d(hidden_dim))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(dropout))
            prev_dim = hidden_dim

        self.mlp = nn.Sequential(*layers) if layers else nn.Identity()
        self.output_dim = hidden_dims[-1] if hidden_dims else mlp_input_dim
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Args:
            x: (batch_size, seq_len, input_dim)
            mask: (batch_size, seq_len) boolean mask

        Returns:
            If pool=True: (batch_size, output_dim)
            If pool=False: (batch_size, seq_len, output_dim)
        """
        # Transpose for Conv1d: (batch, input_dim, seq_len)
        x = x.transpose(1, 2)

        if self.pool:
            conv_outputs = []
            for i, conv in enumerate(self.convs):
                out = conv(x)
                if self.batch_norms is not None:
                    out = self.batch_norms[i](out)
                out = F.relu(out)

                if mask is not None:
                    mask_expanded = mask.unsqueeze(1).float()  # (batch, 1, seq_len)
                    out = out * mask_expanded
                    out = out.max(dim=2)[0]
                else:
                    out = out.max(dim=2)[0]  # (batch, num_filters)

                conv_outputs.append(out)

            x = torch.cat(conv_outputs, dim=1)
            x = self.dropout(x)

            return self.mlp(x)
        else:
            conv_outputs = []
            for i, conv in enumerate(self.convs):
                out = conv(x)
                if self.batch_norms is not None:
                    out = self.batch_norms[i](out)
                out = F.relu(out)
                conv_outputs.append(out)

            # Concatenate along channel dimension: (batch, num_filters*len(kernels), seq_len)
            x = torch.cat(conv_outputs, dim=1)
            x = self.dropout(x)

            # Transpose back: (batch, seq_len, num_filters*len(kernels))
            x = x.transpose(1, 2)

            batch_size, seq_len, _ = x.shape
            x_flat = x.reshape(-1, x.size(-1))  # (B*L, D)
            x_out = self.mlp(x_flat)  # (B*L, output_dim)
            return x_out.reshape(batch_size, seq_len, -1)  # (B, L, output_dim)


class LSTMEmbedder(nn.Module):
    """Bidirectional LSTM embedder with optional pooling."""

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 128,
        num_layers: int = 2,
        bidirectional: bool = True,
        dropout: float = 0.3,
        use_batch_norm: bool = True,
        pool: bool = True
    ):
        super().__init__()

        self.pool = pool

        self.lstm = nn.LSTM(
            input_dim,
            hidden_dim,
            num_layers=num_layers,
            bidirectional=bidirectional,
            dropout=dropout if num_layers > 1 else 0.0,
            batch_first=True
        )

        lstm_output_dim = hidden_dim * 2 if bidirectional else hidden_dim

        self.batch_norm = nn.BatchNorm1d(lstm_output_dim) if use_batch_norm else None
        self.dropout = nn.Dropout(dropout)
        self.output_dim = lstm_output_dim

    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Args:
            x: (batch_size, seq_len, input_dim)
            mask: (batch_size, seq_len) boolean mask

        Returns:
            If pool=True: (batch_size, output_dim)
            If pool=False: (batch_size, seq_len, output_dim)
        """
        if mask is not None:
            lengths = mask.sum(dim=1).cpu()
            x_packed = nn.utils.rnn.pack_padded_sequence(
                x, lengths, batch_first=True, enforce_sorted=False
            )
            output_packed, (h_n, c_n) = self.lstm(x_packed)
            # total_length keeps seq_len aligned with `mask`; pad_packed would otherwise
            # truncate to the batch-max real length.
            output, _ = nn.utils.rnn.pad_packed_sequence(
                output_packed, batch_first=True, total_length=x.size(1)
            )
        else:
            output, (h_n, c_n) = self.lstm(x)

        if self.pool:
            if mask is not None:
                mask_expanded = mask.unsqueeze(-1).float()
                output_masked = output * mask_expanded
                x_pooled = output_masked.sum(dim=1) / mask_expanded.sum(dim=1).clamp(min=1)
            else:
                x_pooled = output.mean(dim=1)

            if self.batch_norm is not None:
                x_pooled = self.batch_norm(x_pooled)

            return self.dropout(x_pooled)
        else:
            return self.dropout(output)


class TransformerEmbedder(nn.Module):
    """Transformer encoder embedder with optional pooling."""

    def __init__(
        self,
        input_dim: int,
        num_layers: int = 3,
        num_heads: int = 4,
        ff_dim: int = 512,
        dropout: float = 0.3,
        use_batch_norm: bool = True,
        pool: bool = True
    ):
        super().__init__()

        self.input_dim = input_dim
        self.pool = pool

        self.positional_encoding = PositionalEncoding(input_dim, dropout=dropout)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=input_dim,
            nhead=num_heads,
            dim_feedforward=ff_dim,
            dropout=dropout,
            batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers, enable_nested_tensor=False)

        self.batch_norm = nn.BatchNorm1d(input_dim) if use_batch_norm else None
        self.dropout = nn.Dropout(dropout)
        self.output_dim = input_dim

    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Args:
            x: (batch_size, seq_len, input_dim)
            mask: (batch_size, seq_len) boolean mask

        Returns:
            If pool=True: (batch_size, output_dim)
            If pool=False: (batch_size, seq_len, output_dim)
        """
        x = self.positional_encoding(x)

        if mask is not None:
            attn_mask = mask == 0   # bool: True = pad = ignore
        else:
            attn_mask = None

        x = self.transformer(x, src_key_padding_mask=attn_mask)

        if self.pool:
            if mask is not None:
                mask_expanded = mask.unsqueeze(-1).float()
                x_masked = x * mask_expanded
                x_pooled = x_masked.sum(dim=1) / mask_expanded.sum(dim=1).clamp(min=1)
            else:
                x_pooled = x.mean(dim=1)

            if self.batch_norm is not None:
                x_pooled = self.batch_norm(x_pooled)

            return self.dropout(x_pooled)
        else:
            return self.dropout(x)


class PositionalEncoding(nn.Module):
    """Positional encoding for transformer."""

    def __init__(self, d_model: int, dropout: float = 0.1, max_len: int = 100):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)

        position = torch.arange(max_len).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model))
        pe = torch.zeros(max_len, d_model)
        pe[:, 0::2] = torch.sin(position * div_term)
        # For odd d_model, there are fewer odd positions than div_term elements
        pe[:, 1::2] = torch.cos(position * div_term[:pe[:, 1::2].size(1)])
        self.register_buffer('pe', pe)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (batch_size, seq_len, d_model)
        """
        x = x + self.pe[:x.size(1)]
        return self.dropout(x)


def get_embedder(
    embedder_type: str,
    input_dim: int,
    config: dict
) -> nn.Module:
    """Factory function to get embedder."""
    pool = config.get('pool', True)

    if embedder_type == "mlp":
        return MLPEmbedder(
            input_dim=input_dim,
            hidden_dims=config.get('hidden_dims', [256, 128]),
            dropout=config.get('dropout', 0.3),
            use_batch_norm=config.get('use_batch_norm', True),
            pool=pool
        )

    elif embedder_type == "cnn":
        return CNNEmbedder(
            input_dim=input_dim,
            num_filters=config.get('cnn_num_filters', 128),
            kernel_sizes=config.get('cnn_kernel_sizes', [3, 5, 7]),
            hidden_dims=config.get('hidden_dims', [256]),
            dropout=config.get('dropout', 0.3),
            use_batch_norm=config.get('use_batch_norm', True),
            pool=pool
        )

    elif embedder_type == "lstm":
        return LSTMEmbedder(
            input_dim=input_dim,
            hidden_dim=config.get('lstm_hidden_dim', 128),
            num_layers=config.get('lstm_num_layers', 2),
            bidirectional=config.get('lstm_bidirectional', True),
            dropout=config.get('dropout', 0.3),
            use_batch_norm=config.get('use_batch_norm', True),
            pool=pool
        )

    elif embedder_type == "transformer":
        return TransformerEmbedder(
            input_dim=input_dim,
            num_layers=config.get('transformer_num_layers', 3),
            num_heads=config.get('transformer_num_heads', 4),
            ff_dim=config.get('transformer_ff_dim', 512),
            dropout=config.get('dropout', 0.3),
            use_batch_norm=config.get('use_batch_norm', True),
            pool=pool
        )
    elif embedder_type == "pooling":
        return PoolingEmbedder(
            input_dim=input_dim,
            pool_type=config.get('pool_type', 'mean')
        )
    else:
        raise ValueError(f"Unknown embedder type: {embedder_type}")


class PoolingEmbedder(nn.Module):
    """Pooling-only embedder: mean, cls or max over the sequence."""

    def __init__(self, input_dim: int, pool_type: str = 'cls'):
        super().__init__()
        self.input_dim = input_dim
        self.output_dim = input_dim
        self.pool_type = pool_type

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """
        Pool sequence.

        Args:
            x: (B, L, D)
            mask: (B, L)

        Returns:
            pooled: (B, D)
        """
        if self.pool_type == 'mean':
            mask_expanded = mask.unsqueeze(-1).float()  # (B, L, 1)
            summed = (x * mask_expanded).sum(dim=1)  # (B, D)
            counts = mask_expanded.sum(dim=1).clamp(min=1)  # (B, 1)
            return summed / counts
        elif self.pool_type == 'cls':
            # Use CLS token (position 0)
            return x[:, 0, :]
        elif self.pool_type == 'max':
            # Padding positions are filled with -inf so they never win the max.
            mask_expanded = mask.unsqueeze(-1).expand_as(x)   # (B, L, D)
            x_masked = x.masked_fill(~mask_expanded.bool(), float('-inf'))
            return x_masked.max(dim=1).values
        else:
            raise ValueError(f"Unknown pool_type: {self.pool_type}")
