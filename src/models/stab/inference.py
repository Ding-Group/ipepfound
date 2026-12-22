"""Base and assay-conditioned binding stability inference."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.utils.config import weights_dir
from . import ASSAYS, ASSAY_VOCAB, STAB_S2_HEADS
from .film import Stage3FiLM


def load_model(ckpt_path: str, device: str) -> torch.nn.Module:
    """Load a base stability checkpoint in evaluation mode."""
    from src.utils.config import ExperimentConfig
    from src.models.factory import get_model

    ck = torch.load(ckpt_path, map_location=device, weights_only=False)
    cfg = ExperimentConfig.load(ck["config"])
    cfg.model.peptide_encoder.iplm_device = device
    model = get_model(cfg).to(device)
    model.load_state_dict(ck["model_state_dict"])
    model.eval()
    return model


def predict_log_hours(model: torch.nn.Module, df: pd.DataFrame, batch_size: int = 256) -> np.ndarray:
    """Return one log1p half-life per row from a base stability model."""
    peps = df["peptide"].astype(str).tolist()
    alls = df["allele"].astype(str).tolist()
    logs = []
    with torch.no_grad():
        for i in range(0, len(peps), batch_size):
            out = model(peptides=peps[i:i + batch_size], alleles=alls[i:i + batch_size])
            logs.append(out.squeeze(-1).float().cpu().numpy())
    return np.concatenate(logs) if logs else np.array([])


def _norm_temp(values, device):
    """Normalise temperatures given in degrees C as the FiLM heads expect (centre 37, scale 12)."""
    return torch.tensor((np.asarray(values, dtype=float) - 37.0) / 12.0,
                        dtype=torch.float32, device=device)


def load_member(filename: str, device: str) -> torch.nn.Module:
    """Load one STAB S2 FiLM head and the S1 checkpoint named in its payload."""
    w = Path(weights_dir())
    payload = torch.load(w / filename, map_location=device, weights_only=False)
    if payload["mode"] != "film_only":
        raise SystemExit(f"{filename}: mode={payload['mode']!r}; this loader assumes the "
                         f"base is the unmodified published STAB S1 checkpoint.")
    base_path = w / payload["base_weights"]
    if not base_path.is_file():
        raise SystemExit(f"{filename} sits on {payload['base_weights']}, which is not in "
                         f"{w}. Fetch it with: python scripts/download_weights.py --task stab")
    base = load_model(str(base_path), device)
    model = Stage3FiLM(base).to(device)
    # strict=False loads only the FiLM parameters; the base already carries its own weights.
    missing, unexpected = model.load_state_dict(payload["film_state_dict"], strict=False)
    if unexpected:
        raise SystemExit(f"{filename}: unexpected FiLM keys {list(unexpected)[:5]}")
    stray = [k for k in missing if not k.startswith("base.")]
    if stray:
        raise SystemExit(f"{filename}: FiLM parameters absent from the file: {stray[:5]}")
    model.eval()
    return model


def predict_hours(peptides, alleles, assays=None, temps=None, device: str | None = None,
                  batch: int = 256) -> np.ndarray:
    """Ensemble half-life in hours: mean of log1p(hours) over the members, then expm1."""

    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    n = len(peptides)
    assays = list(assays) if assays is not None else ["SPA"] * n
    temps = list(temps) if temps is not None else [37.0] * n
    unknown = sorted({a for a in assays if a not in ASSAY_VOCAB})
    if unknown:
        raise SystemExit(f"unknown assay(s) {unknown}; choose from {ASSAYS}")

    ai = torch.tensor([ASSAY_VOCAB[a] for a in assays], dtype=torch.long, device=device)
    tp = _norm_temp(temps, device)
    peps = [str(p).upper().strip() for p in peptides]
    alls = [str(a).strip() for a in alleles]

    logs = []
    for filename in STAB_S2_HEADS:
        model = load_member(filename, device)
        out = []
        with torch.no_grad():
            for s in range(0, n, batch):
                sl = slice(s, s + batch)
                out.append(model(peps[sl], alls[sl], ai[sl], tp[sl]).float().cpu().numpy())
        logs.append(np.concatenate(out))
        del model
        if device == "cuda":
            torch.cuda.empty_cache()
    return np.expm1(np.stack(logs, 0).mean(0))
