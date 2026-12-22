"""Self-contained iPLM peptide encoder.

Defines the iPLM transformer encoder and the ``iPLMPeptideEncoder`` wrapper that
turns peptide strings into residue-level embeddings, loading weights from a
checkpoint plus a YAML config. Encoders return ``(B, 15, D)`` hidden states --
CLS at position 0, residues at 1..L, padding after -- together with a
``(B, 15)`` mask in which 1 marks a real token. ``output_dim`` reports D.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import yaml

from typing import Optional, List

# Vocabulary: ids 0-4 are special tokens, ids 5-24 the amino acids.
_AMINO_ACIDS = "ACDEFGHIKLMNPQRSTVWY"   # 20 AAs, alphabetical
_PAD_ID  = 0
_UNK_ID  = 1  # Reserved by the checkpoint vocabulary.
_CLS_ID  = 2
_MASK_ID = 3
_SEP_ID  = 4
_AA_TO_ID = {aa: i + 5 for i, aa in enumerate(_AMINO_ACIDS)}  # A=5 … Y=24
_VOCAB_SIZE = 25   # 5 special + 20 AA
_MAX_PEP_LEN = 14  # longest peptide (no CLS); T = _MAX_PEP_LEN + 1 = 15


def tokenize_peptides(peptides: list[str]) -> tuple[torch.Tensor, torch.Tensor]:
    """Encode peptide strings with a leading CLS token and a padding mask."""
    ids = torch.zeros(len(peptides), _MAX_PEP_LEN + 1, dtype=torch.long)
    mask = torch.zeros_like(ids)
    ids[:, 0], mask[:, 0] = _CLS_ID, 1
    for i, peptide in enumerate(peptides):
        if not peptide.isascii() or not peptide.isalpha() or len(peptide) > _MAX_PEP_LEN:
            raise ValueError(f"Expected 1–{_MAX_PEP_LEN} residue letters, got {peptide!r}")
        for j, aa in enumerate(peptide.upper(), start=1):
            if aa not in _AA_TO_ID:
                raise ValueError(f"Unsupported residue {aa!r} at position {j}. Use {_AMINO_ACIDS}.")
            ids[i, j] = _AA_TO_ID[aa]
            mask[i, j] = 1
    return ids, mask


@dataclass
class _iPLMConfig:
    vocab_size:     int   = _VOCAB_SIZE
    max_seq_len:    int   = _MAX_PEP_LEN + 1   # 15 (includes CLS)
    n_layers:       int   = 6
    hidden_dim:     int   = 256
    n_heads:        int   = 8
    ff_dim:         int   = 1024
    dropout:        float = 0.0
    context_window: int   = 5


class _LearnedPE(nn.Module):
    def __init__(self, max_len: int, d: int) -> None:
        super().__init__()
        self.pe = nn.Embedding(max_len, d)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.pe(torch.arange(x.size(1), device=x.device))


class _Encoder(nn.Module):
    def __init__(self, cfg: _iPLMConfig) -> None:
        super().__init__()
        self.embedding = nn.Embedding(cfg.vocab_size, cfg.hidden_dim, padding_idx=0)
        self.pos_enc   = _LearnedPE(cfg.max_seq_len, cfg.hidden_dim)
        self.drop      = nn.Dropout(cfg.dropout)
        self.norm_in   = nn.LayerNorm(cfg.hidden_dim)
        self.transformer = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(
                d_model=cfg.hidden_dim, nhead=cfg.n_heads,
                dim_feedforward=cfg.ff_dim, dropout=cfg.dropout,
                activation="gelu", batch_first=True, norm_first=True,
            ),
            num_layers=cfg.n_layers,
            enable_nested_tensor=False,
        )
        self.norm_out = nn.LayerNorm(cfg.hidden_dim)

    def forward(self, ids: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        x = self.norm_in(self.drop(self.pos_enc(self.embedding(ids))))
        return self.norm_out(self.transformer(x, src_key_padding_mask=(mask == 0)))


class _MLMHead(nn.Module):
    """Masked-language-model head."""
    def __init__(self, D: int, V: int) -> None:
        super().__init__()
        self.dense = nn.Linear(D, D)
        self.gelu  = nn.GELU()
        self.norm  = nn.LayerNorm(D)
        self.proj  = nn.Linear(D, V)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(self.norm(self.gelu(self.dense(x))))


class _CTXHead(nn.Module):
    """Flanking-context prediction head."""
    def __init__(self, D: int, out_dim: int) -> None:
        super().__init__()
        self.proj = nn.Sequential(
            nn.Linear(D, D),
            nn.GELU(),
            nn.LayerNorm(D),
            nn.Linear(D, out_dim)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(x)


class _SFHead(nn.Module):
    """Self/foreign classification head."""
    def __init__(self, D: int) -> None:
        super().__init__()
        self.classifier = nn.Linear(D, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(x)


class _iPLM(nn.Module):
    """iPLM encoder together with its pretraining task heads."""
    def __init__(self, cfg: _iPLMConfig) -> None:
        super().__init__()
        self.cfg     = cfg
        self.encoder = _Encoder(cfg)
        V = cfg.vocab_size
        D = cfg.hidden_dim
        W = cfg.context_window
        self.mlm_head = _MLMHead(D, V)
        self.ctx_head = _CTXHead(D, 2 * W * V)
        self.sf_head  = _SFHead(D)

    def encode(self, ids: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """(B, T, D) — full sequence including CLS at position 0."""
        return self.encoder(ids, mask)


class iPLMPeptideEncoderLayerwise(nn.Module):
    """iPLM encoder exposing per-layer forward passes and layer-wise freezing."""

    def __init__(
        self,
        ckpt: str | Path,
        cfg: str | Path,
        device: str | torch.device = "cpu",
    ):
        super().__init__()

        with open(cfg) as f:
            raw = yaml.safe_load(f)
        m = raw["model"]
        model_cfg = _iPLMConfig(
            n_layers=m["n_layers"],
            hidden_dim=m["hidden_dim"],
            n_heads=m["n_heads"],
            ff_dim=m["ff_dim"],
            dropout=0.0,
            context_window=m.get("context_window", 5),
        )

        self._model = _iPLM(model_cfg)
        state = torch.load(ckpt, map_location="cpu", weights_only=False)
        if isinstance(state, dict) and "model" in state:
            state = state["model"]
        self._model.load_state_dict(state, strict=True)
        self._model.eval()

        self._device = torch.device(device)
        self._model = self._model.to(self._device)
        self.output_dim = m["hidden_dim"]
        self._T = _MAX_PEP_LEN + 1  # 15
        self.n_layers = m["n_layers"]

        self.embedding = self._model.encoder.embedding
        self.pos_enc = self._model.encoder.pos_enc
        self.drop = self._model.encoder.drop
        self.norm_in = self._model.encoder.norm_in
        self.transformer_layers = self._model.encoder.transformer.layers
        self.norm_out = self._model.encoder.norm_out

    def encode_to_layer(
        self,
        ids: torch.Tensor,
        mask: torch.Tensor,
        end_layer: int
    ) -> torch.Tensor:
        """
        Forward through embedding + layers 0 to end_layer (inclusive).

        Args:
            ids: (B, T) token IDs
            mask: (B, T) attention mask (1=real, 0=pad)
            end_layer: Last layer to process (0-indexed, inclusive)

        Returns:
            hidden: (B, T, D) hidden states after end_layer
        """
        x = self.norm_in(self.drop(self.pos_enc(self.embedding(ids))))

        src_key_padding_mask = (mask == 0)
        for i in range(end_layer + 1):
            x = self.transformer_layers[i](x, src_key_padding_mask=src_key_padding_mask)

        return x

    def encode_from_layer(
        self,
        hidden: torch.Tensor,
        mask: torch.Tensor,
        start_layer: int
    ) -> torch.Tensor:
        """
        Continue forward from start_layer to final output.

        Args:
            hidden: (B, T, D) hidden states from previous layers
            mask: (B, T) attention mask
            start_layer: First layer to process (0-indexed)

        Returns:
            hidden: (B, T, D) final hidden states (with norm_out applied)
        """
        x = hidden
        src_key_padding_mask = (mask == 0)

        for i in range(start_layer, self.n_layers):
            x = self.transformer_layers[i](x, src_key_padding_mask=src_key_padding_mask)

        return self.norm_out(x)

    def freeze_layers(self, start_layer: int, end_layer: int):
        """
        Freeze layers from start_layer to end_layer (inclusive).

        Layer 0 covers the embedding, positional encoding and input norm.
        """
        if start_layer == 0:
            for param in self.embedding.parameters():
                param.requires_grad = False
            for param in self.pos_enc.parameters():
                param.requires_grad = False
            for param in self.norm_in.parameters():
                param.requires_grad = False

        for i in range(start_layer, min(end_layer + 1, self.n_layers)):
            for param in self.transformer_layers[i].parameters():
                param.requires_grad = False

    def unfreeze_layers(self, start_layer: int, end_layer: int):
        """Unfreeze layers from start_layer to end_layer (inclusive)."""
        if start_layer == 0:
            for param in self.embedding.parameters():
                param.requires_grad = True
            for param in self.pos_enc.parameters():
                param.requires_grad = True
            for param in self.norm_in.parameters():
                param.requires_grad = True

        for i in range(start_layer, min(end_layer + 1, self.n_layers)):
            for param in self.transformer_layers[i].parameters():
                param.requires_grad = True

    def get_layer_parameters(self, start_layer: int, end_layer: int):
        """Return the parameters of layers start_layer..end_layer (inclusive)."""
        params = []

        if start_layer == 0:
            params.extend(list(self.embedding.parameters()))
            params.extend(list(self.pos_enc.parameters()))
            params.extend(list(self.norm_in.parameters()))

        for i in range(start_layer, min(end_layer + 1, self.n_layers)):
            params.extend(list(self.transformer_layers[i].parameters()))

        if end_layer >= self.n_layers - 1:
            params.extend(list(self.norm_out.parameters()))

        return params

    def forward(self, peptides: list[str]) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Encode peptide strings through the full stack.

        Returns:
            hidden: (B, 15, D) on CPU
            mask: (B, 15) on CPU
        """
        ids, mask = tokenize_peptides(peptides)
        device = self.embedding.weight.device
        ids = ids.to(device)
        mask_device = mask.to(device)

        hidden = self.encode_to_layer(ids, mask_device, self.n_layers - 1)
        hidden = self.norm_out(hidden)

        return hidden.cpu().float(), mask


class iPLMPeptideEncoder(nn.Module):
    """
    Encode peptide strings with the pretrained iPLM.

    Returns ``(hidden, mask)`` where hidden is (B, 15, D) float32 -- CLS at
    position 0, residues at 1..L, padding at L+1..14 -- and mask is (B, 15)
    int64 with 1=real, 0=pad. ``output_dim`` is D.
    """

    def __init__(
        self,
        ckpt:       str | Path,
        cfg:        str | Path,
        device:     str | torch.device = "cpu",
        embedding_dim: Optional[int] = None,
        feature_layer: Optional[int] = None,
        mask_aug_prob: float = 0.0,
        mask_aug_seed: Optional[int] = None,
        pretrained: bool = True,
    ) -> None:
        super().__init__()
        with open(cfg) as f:
            raw = yaml.safe_load(f)
        m = raw["model"]
        model_cfg = _iPLMConfig(
            n_layers       = m["n_layers"],
            hidden_dim     = m["hidden_dim"],
            n_heads        = m["n_heads"],
            ff_dim         = m["ff_dim"],
            dropout        = 0.0,
            context_window = m.get("context_window", 5),
        )
        self._model = _iPLM(model_cfg)
        # pretrained=False keeps the random init and ignores `ckpt`.
        if pretrained:
            state = torch.load(ckpt, map_location="cpu", weights_only=False)
            if isinstance(state, dict) and "model" in state:
                state = state["model"]
            self._model.load_state_dict(state, strict=True)
        self._model.eval()

        self._device    = torch.device(device)
        self._model     = self._model.to(self._device)
        self._native_dim = m["hidden_dim"]

        if embedding_dim is not None and embedding_dim != self._native_dim:
            self.projection = nn.Linear(self._native_dim, embedding_dim).to(self._device)
            self.output_dim = embedding_dim
        else:
            self.projection = None
            self.output_dim = self._native_dim

        self._T         = _MAX_PEP_LEN + 1  # 15

        self._feature_layer = feature_layer  # 0-indexed; None = full encoder stack
        if self._feature_layer is not None:
            self.feature_norm = nn.LayerNorm(self._native_dim)

        self.mask_aug_prob = mask_aug_prob
        self._mask_aug_gen = torch.Generator()
        if mask_aug_seed is not None:
            self._mask_aug_gen.manual_seed(mask_aug_seed)

    def _apply_mask_aug(self, ids: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """
        With probability mask_aug_prob, replace one real residue with _MASK_ID.

        `mask` is left unchanged: the [MASK] token remains an attended position.
        """
        B = ids.size(0)
        apply = torch.rand(B, generator=self._mask_aug_gen) < self.mask_aug_prob
        if not apply.any():
            return ids

        ids = ids.clone()
        for i in apply.nonzero(as_tuple=True)[0].tolist():
            real_positions = (mask[i] == 1).nonzero(as_tuple=True)[0]
            real_positions = real_positions[real_positions != 0]  # drop CLS
            if len(real_positions) == 0:
                continue
            pick = real_positions[
                torch.randint(len(real_positions), (1,), generator=self._mask_aug_gen)
            ]
            ids[i, pick] = _MASK_ID
        return ids

    def get_layer_wise_parameters(self):
        """
        Return one trainable parameter group per iPLM layer, tagged with `layer_idx`.

        Layer 0 also carries embedding/pos_enc/norm_in and the last layer norm_out.
        The projection, if present, is emitted without a `layer_idx`.
        """
        enc = self._model.encoder
        param_groups = []
        n_layers = len(enc.transformer.layers)

        for layer_idx, layer in enumerate(enc.transformer.layers):
            params = list(layer.parameters())
            if layer_idx == 0:
                params += list(enc.embedding.parameters())
                params += list(enc.pos_enc.parameters())
                params += list(enc.norm_in.parameters())
            if layer_idx == n_layers - 1:
                params += list(enc.norm_out.parameters())

            trainable = [p for p in params if p.requires_grad]
            if trainable:
                param_groups.append({
                    'name': f'iplm_layer_{layer_idx}',
                    'params': trainable,
                    'layer_idx': layer_idx,
                })

        if getattr(self, 'projection', None) is not None:
            param_groups.append({
                'name': 'projection',
                'params': list(self.projection.parameters()),
            })

        return param_groups


    @property
    def n_layers(self):
        return len(self._model.encoder.transformer.layers)

    def unfreeze_for_finetuning(self, strategy: str = "none"):
        """
        Unfreeze encoder for fine-tuning.

        Args:
            strategy: Freeze strategy ("all", "none", or int N for last N layers)
        """
        if strategy == "all":
            for p in self.parameters():
                p.requires_grad_(False)
        elif strategy is None or str(strategy).lower() in ["none", "null"]:
            for p in self.parameters():
                p.requires_grad_(True)
        elif isinstance(strategy, int):
            for p in self.parameters():
                p.requires_grad_(False)
            N = strategy
            layers = list(self._model.encoder.transformer.layers)
            for layer in layers[-N:]:
                for p in layer.parameters():
                    p.requires_grad_(True)
            for p in self._model.encoder.norm_out.parameters():
                p.requires_grad_(True)

    def forward(self, peptides: list[str]) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Encode a batch of peptide strings.

        Returns
        -------
        hidden : (B, 15, D)  float32  —  CLS at [:, 0], residues at [:, 1:L+1]
        mask   : (B, 15)     int64    —  1 = real, 0 = pad
        """
        ids, mask = tokenize_peptides(peptides)

        if self.training and self.mask_aug_prob > 0:
            ids = self._apply_mask_aug(ids, mask)

        device = self._model.encoder.embedding.weight.device
        ids_dev = ids.to(device)
        mask_dev = mask.to(device)

        if self._feature_layer is None:
            H = self._model.encode(ids_dev, mask_dev)
        else:
            # Features taken mid-stack get feature_norm rather than norm_out.
            enc = self._model.encoder
            x = enc.norm_in(enc.drop(enc.pos_enc(enc.embedding(ids_dev))))
            src_key_padding_mask = (mask_dev == 0)
            for i in range(self._feature_layer + 1):
                x = enc.transformer.layers[i](x, src_key_padding_mask=src_key_padding_mask)
            H = self.feature_norm(x)

        if self.projection is not None:
            H = self.projection(H)
        return H, mask_dev
