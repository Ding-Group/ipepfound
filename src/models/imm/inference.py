"""Immunogenicity prediction with the published iPepFoundIMM ensemble."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from src.utils.config import weights_dir
from . import IMM_HEADS

# Encoder batch width the heads were fitted through; shorter batches shift scores by ~1e-4.
PAD_BATCH = 2048
PAD_PEPTIDE = "A" * 9


def bundle_dir(root: str | Path | None = None) -> Path:
    return Path(root) if root else Path(weights_dir())


class ImmEnsembleDeployed:
    """The ensemble heads, loaded once and reused across `predict` calls."""

    def __init__(self, root: str | Path | None = None, device: str | None = None,
                 pad_batches: bool = True):
        import torch

        self.dir = bundle_dir(root)
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.layer = 12
        self.d_pep = 1024
        self.n_tokens = 15
        self.pad_batches = pad_batches
        self._enc = None
        self._models: list = []

    def _encoder(self):
        """The frozen peptide backbone."""
        if self._enc is None:
            from src.models.encoders.iplm_interface import iPLMPeptideEncoderLayerwise
            from src.utils.config import resolve_weights_path
            # resolve_weights_path expands this placeholder; IPEPFOUND_IPLM_CKPT/CFG override it.
            ckpt = resolve_weights_path("${IPEPFOUND_WEIGHTS}/ipepfound_backbone.pt", "ckpt")
            cfg = resolve_weights_path("${IPEPFOUND_WEIGHTS}/ipepfound_backbone.yaml", "cfg")
            for path in (ckpt, cfg):
                if not Path(path).is_file():
                    raise SystemExit(
                        f"the backbone {path} is missing. Fetch it with\n"
                        f"    python scripts/download_weights.py --task imm")
            enc = iPLMPeptideEncoderLayerwise(ckpt=str(ckpt), cfg=str(cfg),
                                              device=self.device).eval()
            for p in enc.parameters():
                p.requires_grad_(False)
            if enc.n_layers != self.layer:
                raise SystemExit(
                    f"Expected {self.layer} backbone layers, found {enc.n_layers} in {ckpt}.")
            if enc.output_dim != self.d_pep:
                raise SystemExit(
                    f"backbone width {enc.output_dim} != the ensemble's {self.d_pep} ({ckpt}).")
            self._enc = enc
        return self._enc

    def _states(self, peptides: list[str], batch: int = PAD_BATCH):
        """(H, M) for `peptides`: residue states at the deployed layer, and the token mask."""
        import torch
        from src.models.pair.backbone import tokenize

        enc = self._encoder()
        n, T = len(peptides), self.n_tokens
        H = torch.empty((n, T, self.d_pep), dtype=torch.float16, device=self.device)
        M = torch.empty((n, T), dtype=torch.float32, device=self.device)
        with torch.no_grad():
            width = min(batch, PAD_BATCH)
            for s in range(0, n, width):
                chunk = peptides[s:s + width]
                keep = len(chunk)
                if self.pad_batches and keep < width:
                    chunk = chunk + [PAD_PEPTIDE] * (width - keep)
                ids, msk = tokenize(chunk, self.device)
                pad = (msk == 0)
                x = enc.norm_in(enc.drop(enc.pos_enc(enc.embedding(ids))))
                for i in range(enc.n_layers):
                    x = enc.transformer_layers[i](x, src_key_padding_mask=pad)
                H[s:s + keep] = enc.norm_out(x)[:keep].half()
                M[s:s + keep] = msk[:keep].float()
        return H, M

    def _alleles(self, alleles: list[str]):
        """Return the Atchley features for each allele in input order."""
        import torch
        from src.models.encoders.sequence_encoders import MHCEncoder

        uniq = sorted(set(alleles))
        enc = MHCEncoder(encoder_type="pseudo_sequence",
                         encoding_type="atchley", embedding_dim=None)
        unknown = [a for a in uniq if not enc.mhc_db.has_sequence(a)]
        if unknown:
            raise SystemExit(
                f"Unknown alleles in {enc.mhc_db.sequence_file}: {unknown[:8]}")
        with torch.no_grad():
            res, _ = enc(uniq)
        res = res.float().to(self.device)
        idx = {a: i for i, a in enumerate(uniq)}
        rows = torch.tensor([idx[a] for a in alleles], dtype=torch.long, device=self.device)
        return res[rows]

    def load(self) -> "ImmEnsembleDeployed":
        """Load the five IMM heads in checkpoint order."""
        import torch
        from src.models.imm.model import PepMHCHead

        if self._models:
            return self
        models = []
        for name in IMM_HEADS:
            state = torch.load(self.dir / name, map_location="cpu", weights_only=True)
            width = state["pool.trunk.proj_pep.weight"].shape[0]
            model = PepMHCHead(d_pep=self.d_pep, d_tok=width)
            model.load_state_dict(state, strict=True)
            models.append(model.to(self.device).eval())
        self._models = models
        return self

    def member_scores(self, peptides, alleles, batch: int = 4096) -> np.ndarray:
        """Return one probability per head and input row."""
        import torch

        peps = [str(p).upper().strip() for p in peptides]
        bad = [p for p in peps if not p.isascii() or not p.isalpha() or not 8 <= len(p) <= 14]
        if bad:
            raise SystemExit(
                f"{len(bad)} peptide(s) are not 8-14 residue amino-acid strings: {bad[:8]}")
        if batch < 1 or len(peps) != len(alleles):
            raise ValueError("Expected a positive batch size and one allele per peptide")
        self.load()
        scores = np.empty((len(self._models), len(peps)), dtype=np.float32)
        with torch.no_grad():
            for start in range(0, len(peps), batch):
                sl = slice(start, start + batch)
                H, M = self._states(peps[sl], batch)
                mhc = self._alleles([str(a).strip() for a in alleles[sl]])
                for i, model in enumerate(self._models):
                    scores[i, sl] = torch.sigmoid(model(H, M, mhc)).float().cpu().numpy()
                del H, M, mhc
        return scores

    def blend(self, raw: np.ndarray) -> np.ndarray:
        """Average the head probabilities for each row."""
        if len(raw) != len(self._models):
            raise ValueError(f"{len(raw)} member score rows, but {len(self._models)} heads")
        return np.asarray(raw, dtype=float).mean(0)

    def predict(self, peptides, alleles, batch: int = 4096) -> np.ndarray:
        """Blended score per row, input order preserved. Higher = more immunogenic."""
        return self.blend(self.member_scores(peptides, alleles, batch))

    def __len__(self) -> int:
        return len(IMM_HEADS)


def score(peptides, alleles, device: str | None = None,
          root: str | Path | None = None) -> np.ndarray:
    """One-shot convenience wrapper. Reuse an `ImmEnsembleDeployed` for repeated calls."""
    return ImmEnsembleDeployed(root=root, device=device).predict(peptides, alleles)


def self_test(device: str | None = None, *, pad_batches: bool = True, batch: int = 4096) -> None:
    """Check that every IMM head produces valid probabilities."""
    ens = ImmEnsembleDeployed(device=device, pad_batches=pad_batches)
    peptides = ["GILGFVFTL", "NLVPMVATV"]
    scores = ens.member_scores(peptides, ["HLA-A*02:01"] * len(peptides), batch=batch)
    if scores.shape != (len(ens), len(peptides)) or not ((scores >= 0) & (scores <= 1)).all():
        raise SystemExit("IMM self-test failed: invalid head probabilities.")
    print(f"OK: {len(ens)} IMM heads returned valid probabilities.")
