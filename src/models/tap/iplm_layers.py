"""Extract iPLM per-residue features at a chosen layer.

A layer of `"emb"` selects the pre-transformer per-residue code (embedding + positional + input
norm); an integer L selects the output of transformer layer L.
"""
import numpy as np
import torch
import src.models.encoders.iplm_interface as II

from src.utils.config import resolve_weights_path


def build_enc(device: str = "cuda") -> II.iPLMPeptideEncoderLayerwise:
    """Load the peptide backbone for TAP embedding extraction."""
    ckpt = resolve_weights_path("${IPEPFOUND_WEIGHTS}/ipepfound_backbone.pt", "ckpt")
    cfg = resolve_weights_path("${IPEPFOUND_WEIGHTS}/ipepfound_backbone.yaml", "cfg")
    return II.iPLMPeptideEncoderLayerwise(ckpt=ckpt, cfg=cfg, device=device).eval()


@torch.no_grad()
def layer_residues(enc, peptides, layer, pep_len, batch=128):
    """Return (N, pep_len, D) per-residue features (positions 1..pep_len) at `layer` ('emb' or int)."""
    dev = enc.embedding.weight.device
    out = []
    for i in range(0, len(peptides), batch):
        b = peptides[i:i + batch]
        ids, mask = II.tokenize_peptides(b)
        ids, mask = ids.to(dev), mask.to(dev)
        if layer == "emb":
            h = enc.norm_in(enc.drop(enc.pos_enc(enc.embedding(ids))))
        else:
            h = enc.encode_to_layer(ids, mask, layer)
        out.append(h[:, 1:1 + pep_len, :].float().cpu().numpy())
    return np.concatenate(out)


def aa_labels(peptides, pep_len):
    """Per-position amino-acid identity labels, flattened to (N*pep_len,)."""
    return np.array([II._AA_TO_ID.get(a, II._UNK_ID) for p in peptides for a in p.upper()[:pep_len]])


LAYERS = ["emb"] + list(range(12))
