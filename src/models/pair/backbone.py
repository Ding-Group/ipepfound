"""Frozen iPepFound backbone with a learned layer mixture.

Runs the pretrained peptide encoder, snapshots its hidden states at selected
depths and combines them with learned softmax weights before projecting to
`d_out`. Emits peptide residue tokens only: the CLS position is dropped.
"""
from __future__ import annotations

import logging
from pathlib import Path

import torch
import torch.nn as nn

from ..encoders.iplm_interface import iPLMPeptideEncoderLayerwise, tokenize_peptides

logger = logging.getLogger(__name__)


def tokenize(peptides: list[str], device: torch.device | str) -> tuple[torch.Tensor, torch.Tensor]:
    """(ids, mask) of shape (B, 15) — CLS at 0, residues at 1..L, pad after."""
    ids, mask = tokenize_peptides(peptides)
    return ids.to(device), mask.to(device)


class LayerMixBackbone(nn.Module):
    """iPepFound residue states, mixed over selected depths and projected to `d_out`.

    `layers` are snapshot indices: 0 = post-embedding (pre-transformer), k = after the
    k-th transformer block, n_layers = the deployed output (with `norm_out` applied).
    """

    def __init__(
        self,
        ckpt: str | Path,
        cfg: str | Path,
        d_out: int,
        layers: list[int] | None = None,
        freeze: bool = True,
        device: str | torch.device = "cuda",
    ):
        super().__init__()
        self.encoder = iPLMPeptideEncoderLayerwise(ckpt=ckpt, cfg=cfg, device=device)
        self.n_layers = self.encoder.n_layers
        d_in = self.encoder.output_dim

        if layers is None:  # embedding, two interior depths, deployed output
            layers = sorted({0, self.n_layers // 3, 2 * self.n_layers // 3, self.n_layers})
        bad = [k for k in layers if not 0 <= k <= self.n_layers]
        if bad:
            raise ValueError(f"layer snapshots {bad} outside [0, {self.n_layers}]")
        self.layers = sorted(set(layers))

        # One LayerNorm per snapshot puts the depths on a comparable scale before mixing.
        self.snap_norm = nn.ModuleList([nn.LayerNorm(d_in) for _ in self.layers])
        self.mix_logits = nn.Parameter(torch.zeros(len(self.layers)))
        self.proj = nn.Linear(d_in, d_out)
        self.d_out = d_out

        if freeze:
            for p in self.encoder.parameters():
                p.requires_grad_(False)
        self._frozen = freeze

    @property
    def mix_weights(self) -> torch.Tensor:
        return torch.softmax(self.mix_logits, dim=0)

    def _snapshots(self, ids: torch.Tensor, mask: torch.Tensor) -> list[torch.Tensor]:
        enc = self.encoder
        pad = (mask == 0)
        x = enc.norm_in(enc.drop(enc.pos_enc(enc.embedding(ids))))
        wanted, out = set(self.layers), {}
        if 0 in wanted:
            out[0] = x
        for i in range(self.n_layers):
            x = enc.transformer_layers[i](x, src_key_padding_mask=pad)
            k = i + 1
            if k in wanted:
                out[k] = enc.norm_out(x) if k == self.n_layers else x
        return [out[k] for k in self.layers]

    def forward(self, peptides: list[str], device: torch.device | str):
        """(tokens (B, 14, d_out), mask (B, 14), lengths (B,)) — residues only, no CLS."""
        ids, mask = tokenize(peptides, device)
        ctx = torch.no_grad() if self._frozen else torch.enable_grad()
        with ctx:
            snaps = self._snapshots(ids, mask)
        w = self.mix_weights
        mixed = sum(wi * norm(s) for wi, norm, s in zip(w, self.snap_norm, snaps))
        tokens = self.proj(mixed[:, 1:, :])          # drop CLS
        res_mask = mask[:, 1:]                        # (B, 14)
        return tokens, res_mask, res_mask.sum(dim=1)

    def cls_states(self, peptides: list[str], device: torch.device | str) -> torch.Tensor:
        """(B, d_in) CLS vector from the final encoder layer."""
        ids, mask = tokenize(peptides, device)
        with torch.no_grad():
            h = self.encoder.encode_to_layer(ids, mask, self.n_layers - 1)
            return self.encoder.norm_out(h)[:, 0, :]

    def get_layer_wise_parameters(self) -> list[dict]:
        """LLRD groups, mirroring `iPLMPeptideEncoder.get_layer_wise_parameters`.

        Groups with no trainable parameters are omitted; the layer mixture and
        projection are emitted without a `layer_idx`.
        """
        enc = self.encoder
        groups = []
        for idx, layer in enumerate(enc.transformer_layers):
            params = list(layer.parameters())
            if idx == 0:
                params += list(enc.embedding.parameters()) + list(enc.pos_enc.parameters()) \
                          + list(enc.norm_in.parameters())
            if idx == self.n_layers - 1:
                params += list(enc.norm_out.parameters())
            trainable = [p for p in params if p.requires_grad]
            if trainable:
                groups.append({"name": f"iplm_layer_{idx}", "params": trainable, "layer_idx": idx})
        groups.append({
            "name": "layer_mix",
            "params": [self.mix_logits, *self.proj.parameters(), *self.snap_norm.parameters()],
        })
        return groups

    def unfreeze_top(self, n: int) -> None:
        """Unfreeze the top `n` transformer blocks and `norm_out`."""
        if n <= 0:
            return
        self.encoder.unfreeze_layers(self.n_layers - n, self.n_layers - 1)
        for p in self.encoder.norm_out.parameters():
            p.requires_grad_(True)
        self._frozen = False
        logger.info("Unfroze top %d iPepFound blocks (%d trainable backbone params)", n,
                    sum(p.numel() for p in self.encoder.parameters() if p.requires_grad))
