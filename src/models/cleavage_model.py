"""
Peptide-only model for proteasomal cleavage prediction.

    PeptideEncoder
        → [optional boundary_embedding at boundary_left_idx and boundary_right_idx]
        → PeptideEmbedder   (pool=True  →  (B, D_emb))
        → ClassificationHead (→  (B, 1))

The boundary embedding is a learned (2, D_enc) parameter added to the two positions
flanking the cut site. Set `use_boundary_embedding` to enable it.
"""
from __future__ import annotations

import logging
from typing import Dict, List, Optional, Tuple, Union

import torch
import torch.nn as nn

from .encoders.sequence_encoders import PeptideEncoder
from .embedders.sequence_embedders import get_embedder
from .heads import ClassificationHead

logger = logging.getLogger(__name__)

_CONDITIONED_ENCODER_TYPES = frozenset({"iplm_conditioned", "iplm_lora"})


class CleavageModel(nn.Module):
    """Peptide-only binary classifier for proteasomal cleavage site prediction."""

    use_conditioned_architecture: bool = False
    is_cleavage_model: bool = True

    def __init__(self, config) -> None:
        super().__init__()
        self.config = config

        enc_type: str = config.peptide_encoder.type
        if enc_type in _CONDITIONED_ENCODER_TYPES:
            raise ValueError(
                f"CleavageModel does not support encoder type '{enc_type}'. "
                f"Use 'iplm' with iplm_freeze_strategy='all' for a frozen probe "
                f"or iplm_freeze_strategy='none' for fine-tuning."
            )

        self.peptide_encoder = PeptideEncoder(
            encoding_type=enc_type,
            embedding_dim=config.peptide_encoder.embedding_dim,
            esm2_model=config.peptide_encoder.esm2_model,
            esm2_cache_dir=config.peptide_encoder.esm2_cache_dir,
            esm2_frozen=config.peptide_encoder.esm2_frozen,
            iplm_ckpt=getattr(config.peptide_encoder, "iplm_ckpt", None),
            iplm_cfg=getattr(config.peptide_encoder, "iplm_cfg", None),
            iplm_device=getattr(config.peptide_encoder, "iplm_device", "cuda"),
            iplm_freeze_strategy=getattr(config.peptide_encoder, "iplm_freeze_strategy", "all"),
            iplm_random_init=getattr(config.peptide_encoder, "iplm_random_init", False),
            iplm_conditioning_layer=None,   # no MHC conditioning for cleavage
            iplm_mhc_encoding=None,
            iplm_mhc_hidden_dim=None,
            iplm_mhc_output_dim=None,
            iplm_mhc_sequence_file=None,
            iplm_cross_attn_heads=None,
            iplm_freeze_early_layers=getattr(config.peptide_encoder, "iplm_freeze_early_layers", True),
            iplm_freeze_late_layers=getattr(config.peptide_encoder, "iplm_freeze_late_layers", False),
            iplm_lora_rank=getattr(config.peptide_encoder, "iplm_lora_rank", 8),
            iplm_lora_alpha=getattr(config.peptide_encoder, "iplm_lora_alpha", 8.0),
            iplm_lora_dropout=getattr(config.peptide_encoder, "iplm_lora_dropout", 0.1),
            iplm_lora_apply_to=getattr(config.peptide_encoder, "iplm_lora_apply_to", None),
            iplm_lora_target_layers=getattr(config.peptide_encoder, "iplm_lora_target_layers", None),
            use_position_interpolation=getattr(
                config.peptide_encoder, "use_position_interpolation", False
            ),
            iplm_position_interp_target_len=getattr(
                config.peptide_encoder, "iplm_position_interp_target_len", 15
            ),
            iplm_freeze_epochs=getattr(config.peptide_encoder, "iplm_freeze_epochs", 3)
        )

        self.use_boundary_embedding: bool = getattr(config, "use_boundary_embedding", False)
        self.boundary_left_idx:  int = getattr(config, "boundary_left_idx",  5)
        self.boundary_right_idx: int = getattr(config, "boundary_right_idx", 6)

        if self.use_boundary_embedding:
            D = self.peptide_encoder.output_dim
            # (2, D): index 0 = left boundary (P1), index 1 = right boundary (P1')
            self.boundary_embedding = nn.Parameter(torch.zeros(2, D))
        else:
            self.boundary_embedding = None

        # Peptide embedder: (B, L, D_enc) → (B, D_emb)
        embedder_config = {
            "hidden_dims":            list(config.peptide_embedder.hidden_dims),
            "dropout":                config.peptide_embedder.dropout,
            "use_batch_norm":         config.use_batch_norm,
            "cnn_kernel_sizes":       config.peptide_embedder.cnn_kernel_sizes,
            "cnn_num_filters":        config.peptide_embedder.cnn_num_filters,
            "lstm_hidden_dim":        config.peptide_embedder.lstm_hidden_dim,
            "lstm_num_layers":        config.peptide_embedder.lstm_num_layers,
            "lstm_bidirectional":     config.peptide_embedder.lstm_bidirectional,
            "transformer_num_layers": config.peptide_embedder.transformer_num_layers,
            "transformer_num_heads":  config.peptide_embedder.transformer_num_heads,
            "transformer_ff_dim":     config.peptide_embedder.transformer_ff_dim,
            "pool": True,  # always pool: there is no cross-attention here
        }
        self.peptide_embedder = get_embedder(
            config.peptide_embedder.type,
            self.peptide_encoder.output_dim,
            embedder_config,
        )

        # Classification head: (B, D_emb) → (B, 1)
        self.head = ClassificationHead(
            input_dim=self.peptide_embedder.output_dim,
            hidden_dims=config.head_hidden_dims,
            dropout=config.head_dropout,
            use_batch_norm=config.use_batch_norm,
        )

        # Cleavage uses only the peptide branch of the model interface.
        self.mhc_encoder  = None
        self.mhc_embedder = None
        self.interaction  = None

        freeze_strategy = getattr(config.peptide_encoder, "iplm_freeze_strategy", "all")
        logger.info(
            f"[CleavageModel] {enc_type}(freeze={freeze_strategy}, "
            f"D={self.peptide_encoder.output_dim})"
            + (" +BoundaryEmb" if self.use_boundary_embedding else "")
            + f" → {config.peptide_embedder.type}(D={self.peptide_embedder.output_dim})"
            + f" → head(in={self.peptide_embedder.output_dim})"
        )

    def get_layer_wise_parameters(self) -> List[Dict]:
        """Per-layer parameter groups for layer-wise LR decay (from the encoder)."""
        if not hasattr(self.peptide_encoder, "get_layer_wise_parameters"):
            raise AttributeError(
                "PeptideEncoder does not expose get_layer_wise_parameters(). "
                "LLRD requires an iPLM encoder. Use iplm_freeze_strategy='none' "
                "and ensure your PeptideEncoder wraps an iPLM with this method."
            )
        return self.peptide_encoder.get_layer_wise_parameters()

    @property
    def n_layers(self) -> int:
        """Number of transformer layers in the encoder (for LLRD scheduling)."""
        if hasattr(self.peptide_encoder, "n_layers"):
            return self.peptide_encoder.n_layers
        raise AttributeError("PeptideEncoder does not expose n_layers.")

    def forward(
        self,
        pep_encoded: torch.Tensor = None,
        pep_mask: torch.Tensor = None,
        mhc_encoded: Optional[torch.Tensor] = None,
        mhc_mask: Optional[torch.Tensor] = None,
        labels: Optional[torch.Tensor] = None,
        apply_mixup: bool = False,
        mixup_alpha: float = 0.2,
        peptides: Optional[list] = None,
        alleles: Optional[list] = None,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:

        # Optional string input: run the encoder inside forward.
        if peptides is not None:
            device = next(self.parameters()).device
            pep_encoded, pep_mask = self.peptide_encoder(peptides)
            pep_encoded = pep_encoded.to(device)
            pep_mask    = pep_mask.to(device)

        if self.use_boundary_embedding and self.boundary_embedding is not None:
            pep_encoded = pep_encoded.clone()
            pep_encoded[:, self.boundary_left_idx,  :] += self.boundary_embedding[0]
            pep_encoded[:, self.boundary_right_idx, :] += self.boundary_embedding[1]

        pep_rep: torch.Tensor = self.peptide_embedder(pep_encoded, pep_mask)

        labels_mixed = labels
        if apply_mixup and self.training and labels is not None and pep_rep.size(0) > 1:
            indices = torch.randperm(pep_rep.size(0), device=pep_rep.device)
            lam = (
                torch.distributions.Beta(mixup_alpha, mixup_alpha)
                .sample()
                .to(pep_rep.device)
            )
            pep_rep      = lam * pep_rep      + (1 - lam) * pep_rep[indices]
            labels_mixed = lam * labels_mixed + (1 - lam) * labels_mixed[indices]

        logits: torch.Tensor = self.head(pep_rep)

        if labels is not None:
            return logits, labels_mixed
        return logits

    def predict_proba(
        self,
        pep_encoded: torch.Tensor,
        pep_mask: torch.Tensor,
        mhc_encoded: Optional[torch.Tensor] = None,
        mhc_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        logits = self(pep_encoded, pep_mask, apply_mixup=False, labels=None)
        return torch.sigmoid(logits).squeeze(-1)
