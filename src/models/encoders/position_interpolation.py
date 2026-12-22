"""Position interpolation for the iPLM peptide encoder.

Released checkpoints use the original position embeddings and leave
interpolation disabled.

Reference:
    Chen et al. (2023) "Extending Context Window of Large Language Models
    via Positional Interpolation." https://arxiv.org/abs/2306.15595
"""
from __future__ import annotations

import logging
import types
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

logger = logging.getLogger(__name__)

# Special token IDs; must match iplm_interface.py.
_CLS_ID = 2
_UNK_ID = 1
_AA_TO_ID = {aa: i + 5 for i, aa in enumerate("ACDEFGHIKLMNPQRSTVWY")}


def _make_long_forward(target_len: int):
    """Return an iPLMPeptideEncoder.forward that builds (B, target_len) inputs."""
    max_aa = target_len - 1  # residue slots = total slots minus CLS

    def forward(self, peptides):
        B   = len(peptides)
        T   = target_len
        ids  = torch.zeros(B, T, dtype=torch.long)
        mask = torch.zeros(B, T, dtype=torch.long)
        ids[:, 0]  = _CLS_ID
        mask[:, 0] = 1

        for i, pep in enumerate(peptides):
            for j, aa in enumerate(pep.upper()[:max_aa]):
                ids[i, j + 1]  = _AA_TO_ID.get(aa, _UNK_ID)
                mask[i, j + 1] = 1

        if self.training and self.mask_aug_prob > 0:
            ids = self._apply_mask_aug(ids, mask)

        ids_dev  = ids.to(self._device)
        mask_dev = mask.to(self._device)

        if self._feature_layer is None:
            H = self._model.encode(ids_dev, mask_dev)
        else:
            enc = self._model.encoder
            x = enc.norm_in(enc.drop(enc.pos_enc(enc.embedding(ids_dev))))
            src_key_padding_mask = (mask_dev == 0)
            for k in range(self._feature_layer + 1):
                x = enc.transformer.layers[k](x, src_key_padding_mask=src_key_padding_mask)
            H = self.feature_norm(x)

        if self.projection is not None:
            H = self.projection(H)
        return H, mask.to(self._device)

    return forward


class InterpolatedPositionEmbedding(nn.Module):
    """
    Replacement for the nn.Embedding inside _LearnedPE.

    Positions up to max_trained_len are a standard lookup; longer sequences
    linearly interpolate the table. The weight Parameter is shared by reference
    with the original embedding.
    """

    def __init__(self, original: nn.Embedding, max_trained_len: int) -> None:
        super().__init__()
        self.weight          = original.weight      # shared Parameter (L_train, D)
        self.max_trained_len = max_trained_len
        self.embedding_dim   = original.embedding_dim
        self.num_embeddings  = original.num_embeddings

    def forward(self, position_ids: torch.Tensor) -> torch.Tensor:
        """
        Args:
            position_ids: 1D tensor of shape (seq_len,) — from arange(seq_len).
        Returns:
            (seq_len, D) position embeddings, broadcast-compatible with (B, seq_len, D).
        """
        seq_len = position_ids.shape[0]

        if seq_len <= self.max_trained_len:
            return F.embedding(position_ids, self.weight)

        return F.embedding(position_ids, self._interpolate(seq_len))

    def _interpolate(self, target_len: int) -> torch.Tensor:
        """
        Linearly interpolate weight table: (L_train, D) → (target_len, D).
        align_corners=True: pos 0 maps to 0, pos L_train-1 maps to target_len-1.
        """
        w = self.weight.float()
        w = w.unsqueeze(0).transpose(1, 2)                    # (1, D, L_train)
        w = F.interpolate(w, size=target_len, mode="linear", align_corners=True)
        w = w.transpose(1, 2).squeeze(0)                      # (target_len, D)
        return w.to(self.weight.dtype)


def patch_iplm_for_long_sequences(
    encoder,               # iPLMPeptideEncoder instance
    target_len: int,
) -> bool:
    """
    Patch an iPLMPeptideEncoder to handle sequences longer than max_trained_len.

    Replaces encoder.forward with a version that builds (B, target_len) inputs
    and swaps _LearnedPE.pe for an InterpolatedPositionEmbedding.

    Args:
        encoder:    An iPLMPeptideEncoder instance.
        target_len: The sequence length you will feed, including the CLS token.

    Returns:
        True if patches were applied, False if no action was needed.
    """
    try:
        pe_module = encoder._model.encoder.pos_enc.pe  # nn.Embedding(max_len, D)
        max_trained_len = pe_module.num_embeddings
    except AttributeError:
        logger.error(
            "[PositionInterpolation] Could not find encoder._model.encoder.pos_enc.pe. "
            "Check that the encoder is an iPLMPeptideEncoder from iplm_interface.py."
        )
        return False

    if target_len <= max_trained_len:
        logger.info(
            f"[PositionInterpolation] target_len={target_len} <= "
            f"max_trained_len={max_trained_len}. No patch needed."
        )
        return True

    logger.info(
        f"[PositionInterpolation] Patching iPLMPeptideEncoder: "
        f"max_trained_len={max_trained_len} → target_len={target_len} "
        f"(scale={target_len / max_trained_len:.2f}x, "
        f"residue slots: {max_trained_len - 1} → {target_len - 1})"
    )

    encoder.forward = types.MethodType(_make_long_forward(target_len), encoder)
    encoder._T = target_len
    logger.info(
        f"[PositionInterpolation] Patched forward(): "
        f"input tensors now (B, {target_len}), "
        f"AA loop now pep[:{target_len - 1}]"
    )

    D = pe_module.embedding_dim
    patched_pe = InterpolatedPositionEmbedding(pe_module, max_trained_len)
    encoder._model.encoder.pos_enc.pe = patched_pe
    logger.info(
        f"[PositionInterpolation] Patched pos_enc.pe: "
        f"nn.Embedding({max_trained_len}, {D}) → InterpolatedPositionEmbedding, "
        f"weight shared by reference (LLRD unaffected)"
    )

    return True
