"""TAP transport prediction with the fitted five-fold ensemble."""
import hashlib
import pickle
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from src.utils.config import resolve_weights_path, weights_dir
from .features import emb_residues
from .iplm_layers import build_enc


def _load_folds(cache: Path | None) -> dict:
    path = Path(weights_dir()) / "ipepfound_tap.pkl"
    if cache is not None and not path.exists():
        path = cache / path.name
    if path.exists():
        obj = pickle.loads(path.read_bytes())
        ckpt = resolve_weights_path("${IPEPFOUND_WEIGHTS}/ipepfound_backbone.pt", "ckpt")
        with open(ckpt, "rb") as handle:
            digest = hashlib.sha1(handle.read(1_000_000)).hexdigest()[:12]
        if obj.get("iplm_hash") == digest:
            if "folds" not in obj:
                raise ValueError(
                    f"{path} lacks the five fitted TAP folds. Re-download with "
                    "scripts/download_weights.py --task tap")
            return obj
    raise FileNotFoundError(
        "Missing or incompatible ipepfound_tap.pkl. Run scripts/download_weights.py --task tap")


def predict_tap(peptides: Sequence[str], device: str = "cuda", *,
                cache: Path | None = None, batch_size: int = 64) -> np.ndarray:
    """Average the five fold predictions in input order."""
    obj = _load_folds(cache)
    enc = build_enc(device)
    result = []
    for start in range(0, len(peptides), batch_size):
        batch = list(peptides[start:start + batch_size])
        embeddings = emb_residues(enc, batch, batch_size=batch_size).reshape(-1, obj["D"])
        preds = []
        for fold in obj["folds"]:
            features = fold["pca"].transform(embeddings).reshape(len(batch), obj["L"] * obj["k"])
            preds.append(fold["gbm"].predict(fold["scaler"].transform(features)))
        result.append(np.mean(preds, axis=0))
    return np.concatenate(result)
