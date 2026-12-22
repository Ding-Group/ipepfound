"""
MHC-conditioned attention-pool model over a frozen iPLM peptide encoder.

The peptide encoder returns per-position states H (B, 15, D) and a mask M (B, 15)
with CLS at position 0; the allele is encoded as a flattened Atchley
pseudo-sequence vector m. The pooled peptide summary, the MHC vector and any
config-enabled optional streams are concatenated and passed to an MLP head.
"""
import math
import os
import logging
from typing import List, Optional

import numpy as np
import torch
import torch.nn as nn

from .encoders.iplm_interface import iPLMPeptideEncoder
from .encoders.sequence_encoders import MHCEncoder
from .heads import ClassificationHead

logger = logging.getLogger(__name__)

# Length of the physicochemical descriptor; its feature order must not change.
_CHEM_DIM = 8


def protparam_features(peptide: str) -> np.ndarray:
    """Fixed 8-d physicochemical descriptor of a peptide:
    [gravy, instability_index, isoelectric_point, aromaticity,
     molecular_weight/1000, helix_frac, turn_frac, sheet_frac].
    Returns zeros for empty / non-standard input.
    """
    if not peptide:
        return np.zeros(_CHEM_DIM, dtype=np.float32)
    try:
        from Bio.SeqUtils.ProtParam import ProteinAnalysis
        a = ProteinAnalysis(peptide.upper())
        helix, turn, sheet = a.secondary_structure_fraction()
        return np.array([
            a.gravy(), a.instability_index(), a.isoelectric_point(),
            a.aromaticity(), a.molecular_weight() / 1000.0,
            helix, turn, sheet,
        ], dtype=np.float32)
    except Exception:
        return np.zeros(_CHEM_DIM, dtype=np.float32)


class MHCAttnPool(nn.Module):
    """MHC-conditioned attentional pooling.

    Query comes from the MHC vector; keys/values come from the peptide positions.
    Returns a pooled peptide summary `z (B, d_v)`. The CLS token (position 0) is
    excluded from the pool so only residue positions are attended.
    """

    def __init__(self, d_pep: int, d_mhc: int, d_k: int = 128, d_v: int = 128):
        super().__init__()
        self.d_k = d_k
        self.W_q = nn.Linear(d_mhc, d_k)
        self.W_k = nn.Linear(d_pep, d_k)
        self.W_v = nn.Linear(d_pep, d_v)

    def forward(self, m: torch.Tensor, H: torch.Tensor, M: torch.Tensor) -> torch.Tensor:
        # m: (B, d_mhc)   H: (B, L, d_pep)   M: (B, L) with 1=real, 0=pad; pos 0 = CLS
        q = self.W_q(m)                                   # (B, d_k)
        K = self.W_k(H)                                   # (B, L, d_k)
        V = self.W_v(H)                                   # (B, L, d_v)
        e = (q.unsqueeze(1) * K).sum(-1) / math.sqrt(self.d_k)   # (B, L)

        # Attend real residues only: mask padding, then exclude CLS (position 0).
        e = e.masked_fill(M == 0, float("-inf"))
        e[:, 0] = float("-inf")

        alpha = torch.softmax(e, dim=1)                   # (B, L)
        # A row with no valid position is all -inf, which softmaxes to NaN.
        alpha = torch.nan_to_num(alpha, nan=0.0)
        z = (alpha.unsqueeze(-1) * V).sum(1)              # (B, d_v)
        return z


class ImmStreams(nn.Module):
    """Group the pooling and optional feature modules under `AttentionPoolModel.peptide_embedder`."""

    def __init__(self, d_pep, d_mhc, d_attn, use_anchor, use_chem, d_chem,
                 use_cleavage=False, d_cleavage=1, cleavage_scores="",
                 use_flank=False, d_flank=50, flank_scores="",
                 use_prototype=False, proto_k=256, proto_dim=128,
                 proto_bank="", proto_tau_init=1.0):
        super().__init__()
        self.main_pool = MHCAttnPool(d_pep=d_pep, d_mhc=d_mhc, d_k=d_attn, d_v=d_attn)
        self.anchor_pool = (
            MHCAttnPool(d_pep=d_pep, d_mhc=d_mhc, d_k=d_attn, d_v=d_attn)
            if use_anchor else None
        )
        self.chem_norm = nn.BatchNorm1d(d_chem) if use_chem else None
        self._chem_cache = {}

        self.cleavage_norm = nn.BatchNorm1d(d_cleavage) if use_cleavage else None
        self._cleavage_dim = d_cleavage
        self._cleavage_lut = self._load_cleavage_lut(cleavage_scores, d_cleavage) if use_cleavage else {}

        self.flank_norm = nn.BatchNorm1d(d_flank) if use_flank else None
        self._flank_dim = d_flank
        self._flank_lut = self._load_flank_lut(flank_scores, d_flank) if use_flank else {}

        self.prototypes = None
        if use_prototype:
            P = self._init_prototypes(proto_bank, proto_k, proto_dim)   # (K, d_p)
            self.proto_dim = P.shape[1]
            self.prototypes = nn.Parameter(P)
            self.proto_query = nn.Linear(d_attn, self.proto_dim)        # (B, d_attn) -> (B, d_p)
            self.proto_log_tau = nn.Parameter(torch.tensor(float(math.log(proto_tau_init))))

    @staticmethod
    def _random_prototypes(k, d_p):
        """Unit-norm random rows of shape (k, d_p)."""
        P = torch.randn(k, d_p)
        return P / P.norm(dim=1, keepdim=True).clamp_min(1e-8)

    @staticmethod
    def _init_prototypes(bank_path, k, d_p):
        """Load optional prototypes or initialize unit vectors."""
        if bank_path and os.path.exists(bank_path):
            data = torch.load(bank_path, map_location="cpu", weights_only=False)
            P = data["prototypes"].float()
            if P.dim() != 2:
                raise ValueError(
                    f"prototype bank {bank_path!r} must be 2-D (K, d_p), got {tuple(P.shape)}")
            logger.info("Loaded %d prototypes (d_p=%d) from %s", P.shape[0], P.shape[1], bank_path)
            return P.clone()
        if bank_path:
            logger.warning("prototype bank %r not found; using random init (fine-tuned "
                           "prototypes restored from checkpoint if present).", bank_path)
        return ImmStreams._random_prototypes(k, d_p)

    def match_strength(self, z_imm: torch.Tensor) -> torch.Tensor:
        """Smooth best-prototype match strength m_str (B, 1) from the pooled summary z_imm."""
        r = self.proto_query(z_imm)                                     # (B, d_p)
        sim = (r @ self.prototypes.t()) / math.sqrt(self.proto_dim)     # (B, K)
        # Clamp keeps (1/tau) * logsumexp(tau * sim) from overflowing.
        tau = torch.exp(self.proto_log_tau.clamp(-4.0, 4.0))
        return (1.0 / tau) * torch.logsumexp(tau * sim, dim=1, keepdim=True)  # (B, 1)

    def chem_features(self, peptides: List[str], device) -> torch.Tensor:
        rows = []
        for p in peptides:
            v = self._chem_cache.get(p)
            if v is None:
                v = protparam_features(p)
                self._chem_cache[p] = v
            rows.append(v)
        arr = np.stack(rows, axis=0)                 # (B, d_chem) float32
        return torch.from_numpy(arr).to(device)

    @staticmethod
    def _load_cleavage_lut(path, d_cleavage):
        """Load optional cleavage scores. Missing files yield an empty lookup."""
        if not path or not os.path.exists(path):
            if path:
                logger.warning("cleavage scores %r not found; cleavage stream is all-zeros.", path)
            return {}
        import pandas as pd
        df = pd.read_parquet(path)
        cols = ["cterm_score"] + (["nterm_score"] if d_cleavage >= 2 else [])
        missing = [c for c in ["peptide"] + cols if c not in df.columns]
        if missing:
            raise ValueError(f"cleavage scores {path!r} missing columns {missing} (have {list(df.columns)})")
        vals = df[cols].to_numpy(dtype=np.float32)
        lut = {pep: row for pep, row in zip(df["peptide"].tolist(), vals)}
        logger.info("Loaded %d cleavage scores (d=%d) from %s", len(lut), d_cleavage, path)
        return lut

    def cleavage_features(self, peptides: List[str], device) -> torch.Tensor:
        zero = np.zeros(self._cleavage_dim, dtype=np.float32)
        arr = np.stack([self._cleavage_lut.get(p, zero) for p in peptides], axis=0)  # (B, d_cleavage)
        return torch.from_numpy(arr).to(device)

    @staticmethod
    def _load_flank_lut(path, d_flank):
        """Load optional flank features. Missing files yield an empty lookup."""
        if not path or not os.path.exists(path):
            if path:
                logger.warning("flank features %r not found; flank stream is all-zeros.", path)
            return {}
        import pandas as pd
        df = pd.read_parquet(path)
        cols = [f"f{i}" for i in range(d_flank)]
        missing = [c for c in ["peptide"] + cols if c not in df.columns]
        if missing:
            raise ValueError(f"flank features {path!r} missing columns {missing[:4]}... (have {list(df.columns)[:6]})")
        vals = df[cols].to_numpy(dtype=np.float32)
        lut = {pep: row for pep, row in zip(df["peptide"].tolist(), vals)}
        logger.info("Loaded %d flank features (d=%d) from %s", len(lut), d_flank, path)
        return lut

    def flank_features(self, peptides: List[str], device) -> torch.Tensor:
        zero = np.zeros(self._flank_dim, dtype=np.float32)
        arr = np.stack([self._flank_lut.get(p, zero) for p in peptides], axis=0)  # (B, d_flank)
        return torch.from_numpy(arr).to(device)


class AttentionPoolModel(nn.Module):
    """Frozen iPLM encoder + MHC-conditioned attention pool + MLP head."""

    def __init__(self, config):
        super().__init__()
        self.config = config
        pe = config.peptide_encoder
        me = config.mhc_encoder

        self.peptide_encoder = iPLMPeptideEncoder(
            ckpt=pe.iplm_ckpt,
            cfg=pe.iplm_cfg,
            device=getattr(pe, "iplm_device", "cuda"),
            pretrained=not getattr(pe, "iplm_random_init", False),
        )
        self.peptide_encoder.unfreeze_for_finetuning(
            getattr(pe, "iplm_freeze_strategy", "all")
        )
        d_pep = self.peptide_encoder.output_dim

        self.mhc_encoder_raw = MHCEncoder(
            encoder_type=getattr(me, "type", "pseudo_sequence"),
            sequence_file=me.sequence_file,
            encoding_type=getattr(me, "encoding_type", "atchley"),
            embedding_dim=None,   # keep raw per-residue Atchley dims (no projection)
        )
        # Probe the encoder rather than hard-coding the flattened MHC dim.
        try:
            with torch.no_grad():
                probe, _ = self.mhc_encoder_raw(["HLA-A*02:01"])
            d_mhc = int(probe.flatten(1).shape[1])
        except Exception as e:
            raise RuntimeError(
                "Failed to probe the MHC encoder output dim (encoding_type="
                f"{getattr(me, 'encoding_type', 'atchley')!r}); cannot size the "
                f"classification head. Original error: {e}"
            ) from e

        self.use_anchor = bool(getattr(config, "imm_use_anchor", False))
        self.use_chem = bool(getattr(config, "imm_use_chem", False))
        self.anchor_k = int(getattr(config, "imm_anchor_k", 4))
        want_sf = bool(getattr(config, "imm_use_selfforeign", False))
        has_sf = hasattr(getattr(self.peptide_encoder, "_model", None), "sf_head")
        self.use_sf = want_sf and has_sf
        if want_sf and not has_sf:
            logger.warning("imm_use_selfforeign set but iPLM has no sf_head; "
                           "disabling the self/foreign stream.")
        self.use_prototype = bool(getattr(config, "imm_use_prototype", False))
        self.use_cleavage = bool(getattr(config, "imm_use_cleavage", False))
        self.cleavage_dim = int(getattr(config, "imm_cleavage_dim", 1))
        self.use_flank = bool(getattr(config, "imm_use_flank", False))
        self.flank_dim = int(getattr(config, "imm_flank_dim", 50))

        d_attn = int(getattr(config, "imm_attn_dim", 128))
        d_chem = _CHEM_DIM

        self.peptide_embedder = ImmStreams(
            d_pep=d_pep, d_mhc=d_mhc, d_attn=d_attn,
            use_anchor=self.use_anchor, use_chem=self.use_chem, d_chem=d_chem,
            use_cleavage=self.use_cleavage, d_cleavage=self.cleavage_dim,
            cleavage_scores=getattr(config, "imm_cleavage_scores", "") or "",
            use_flank=self.use_flank, d_flank=self.flank_dim,
            flank_scores=getattr(config, "imm_flank_scores", "") or "",
            use_prototype=self.use_prototype,
            proto_k=int(getattr(config, "imm_proto_k", 256)),
            proto_dim=int(getattr(config, "imm_proto_dim", 128)),
            proto_bank=getattr(config, "imm_proto_bank", "") or "",
            proto_tau_init=float(getattr(config, "imm_proto_tau_init", 1.0)),
        )

        # Head input = concat[z_imm, (z_anc), (c), (cleave), (flank), (s), m, (m_str)].
        feat_dim = (
            d_attn
            + (d_attn if self.use_anchor else 0)
            + (d_chem if self.use_chem else 0)
            + (self.cleavage_dim if self.use_cleavage else 0)
            + (self.flank_dim if self.use_flank else 0)
            + (1 if self.use_sf else 0)
            + d_mhc
            + (1 if self.use_prototype else 0)
        )
        self.feature_norm = nn.LayerNorm(feat_dim) if getattr(config, "use_feature_norm", True) else None
        self.head = ClassificationHead(
            input_dim=feat_dim,
            hidden_dims=config.head_hidden_dims,
            dropout=config.head_dropout,
            use_batch_norm=config.use_batch_norm,
        )

        self.use_cleavage_aux = bool(getattr(config, "imm_cleavage_aux", False))
        self.cleavage_aux_head = nn.Linear(d_pep, 1) if self.use_cleavage_aux else None

        # Training and inference use these settings to select the model path.
        self.use_conditioned_architecture = True
        self.mhc_encoder = None   # no separate MHC tower
        self.predicts_from_strings = True

    def cleavage_logits(self, peptides: List[str]) -> torch.Tensor:
        """(B, 1) cleavage logits from the iPLM CLS vector; requires imm_cleavage_aux."""
        H, _ = self.peptide_encoder(peptides)          # (B, T, D)
        cls = H[:, 0, :].to(self.cleavage_aux_head.weight.device)
        return self.cleavage_aux_head(cls)             # (B, 1)

    def _encode_mhc(self, alleles: List[str]) -> torch.Tensor:
        enc, _ = self.mhc_encoder_raw(alleles)   # (B, 34, atchley_dim)
        return enc.flatten(1)                    # (B, d_mhc)

    def _anchor_mask(self, M: torch.Tensor) -> torch.Tensor:
        """Mask (same 1=keep/0=drop convention as M) selecting the front-k and
        back-k residues. CLS (pos 0) and padding are excluded; short peptides
        collapse to the union of front/back (i.e. all residues)."""
        B, T = M.shape
        lengths = M.sum(dim=1) - 1                              # (B,) true residue count L
        pos = torch.arange(T, device=M.device).unsqueeze(0)    # (1, T)
        k = self.anchor_k
        front = (pos >= 1) & (pos <= k)                         # residues 1..k
        back = (pos >= (lengths - k + 1).unsqueeze(1)) & (pos <= lengths.unsqueeze(1))
        anchor = (front | back) & M.bool()                     # drop CLS + padding
        return anchor.to(M.dtype)

    def forward(
        self,
        peptides: Optional[List[str]] = None,
        alleles: Optional[List[str]] = None,
        labels: Optional[torch.Tensor] = None,
        apply_mixup: bool = False,
        mixup_alpha: float = 0.0,
    ) -> torch.Tensor:
        """Returns logits of shape (B, 1), or (logits, labels_mixed) when
        embedding-level mixup is applied."""
        H, M = self.peptide_encoder(peptides)          # (B, 15, D), (B, 15)
        m = self._encode_mhc(alleles).to(H.device)     # (B, d_mhc)
        M = M.to(H.device)
        emb = self.peptide_embedder

        z_imm = emb.main_pool(m, H, M)                 # (B, d_attn)
        parts = [z_imm]
        if self.use_anchor:
            parts.append(emb.anchor_pool(m, H, self._anchor_mask(M)))
        if self.use_chem:
            parts.append(emb.chem_norm(emb.chem_features(peptides, H.device)))
        if self.use_cleavage:
            parts.append(emb.cleavage_norm(emb.cleavage_features(peptides, H.device)))
        if self.use_flank:
            parts.append(emb.flank_norm(emb.flank_features(peptides, H.device)))
        if self.use_sf:
            parts.append(self.peptide_encoder._model.sf_head(H[:, 0, :]))       # (B, 1)
        parts.append(m)
        if self.use_prototype:
            parts.append(emb.match_strength(z_imm))    # (B, 1)

        feat = torch.cat(parts, dim=-1)
        if self.feature_norm is not None:
            feat = self.feature_norm(feat)

        if apply_mixup and self.training and labels is not None \
                and mixup_alpha > 0 and feat.size(0) > 1:
            lam = torch.distributions.Beta(mixup_alpha, mixup_alpha).sample().to(feat.device)
            idx = torch.randperm(feat.size(0), device=feat.device)
            feat = lam * feat + (1 - lam) * feat[idx]
            labels_mixed = lam * labels + (1 - lam) * labels[idx]
            return self.head(feat), labels_mixed       # (B, 1), (B, ...)

        return self.head(feat)                         # (B, 1)

    @torch.no_grad()
    def predict_proba(self, peptides: List[str], alleles: List[str]) -> torch.Tensor:
        """Return one probability per input. Runs in eval mode."""
        was_training = self.training
        self.eval()
        logits = self.forward(peptides=peptides, alleles=alleles)
        probs = torch.sigmoid(logits).squeeze(-1)
        if was_training:
            self.train()
        return probs
