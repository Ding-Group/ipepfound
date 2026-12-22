"""Assay-independent stability ensemble."""
from collections.abc import Sequence

import numpy as np
import pandas as pd

from .inference import load_model, predict_log_hours


def ensemble_hours(ckpts: Sequence[str], df: pd.DataFrame, device: str,
                   batch_size: int = 256) -> np.ndarray:
    """Average log1p half-lives across checkpoints and convert to hours."""
    logs = [predict_log_hours(load_model(path, device), df, batch_size=batch_size) for path in ckpts]
    return np.expm1(np.stack(logs, axis=0).mean(axis=0))
