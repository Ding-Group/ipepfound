"""Shared loading and batched scoring for individual iPepFound checkpoints."""
import sys

import numpy as np
import torch
from tqdm import tqdm

from src.models.base_model import MultiTaskModel
from src.models.factory import get_model
from src.utils.config import ExperimentConfig


class CheckpointPredictor:
    """Reconstruct one checkpoint and score rows in input order."""

    def __init__(self, checkpoint_path: str, device: str = "cuda", batch_size: int = 512,
                 *, task: str | None = None) -> None:
        if batch_size < 1:
            raise ValueError("batch_size must be positive")
        self.device = device if torch.cuda.is_available() else "cpu"
        self.batch_size = batch_size
        self.task = task
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        self.config = ExperimentConfig.load(checkpoint["config"])
        self.config.model.peptide_encoder.iplm_device = self.device
        self.model = get_model(self.config, task=task)
        self.model.load_state_dict(checkpoint["model_state_dict"], strict=True)
        self.model.to(self.device).eval()

    def _score_batch(self, peptides: list[str], alleles: list[str],
                     task: str | None) -> torch.Tensor:
        model = self.model
        if getattr(model, "predicts_from_strings", False):
            return model.predict_proba(peptides, alleles)

        mhc = mhc_mask = None
        if getattr(model, "use_conditioned_architecture", False):
            pep, pep_mask = model.peptide_encoder(peptides, alleles)
        else:
            pep, pep_mask = model.peptide_encoder(peptides)
            if not getattr(model, "is_cleavage_model", False):
                mhc, mhc_mask = model.mhc_encoder(alleles)
                mhc, mhc_mask = mhc.to(self.device), mhc_mask.to(self.device)

        inputs = (pep.to(self.device), pep_mask.to(self.device), mhc, mhc_mask)
        if isinstance(model, MultiTaskModel):
            if task is None:
                raise ValueError("Must specify task for MTL model")
            return model.predict_proba(*inputs, task=task)
        return model.predict_proba(*inputs)

    @torch.no_grad()
    def predict_batch(self, peptides: list[str], alleles: list[str],
                      task: str | None = None) -> np.ndarray:
        """Return one score per input pair, processing at most batch_size rows at once."""
        if len(peptides) != len(alleles):
            raise ValueError("Number of peptides and alleles must match")
        if not len(peptides):
            return np.empty(0, dtype=np.float32)

        scores = []
        starts = range(0, len(peptides), self.batch_size)
        for start in tqdm(starts, disable=not sys.stderr.isatty() or len(starts) == 1):
            rows = slice(start, start + self.batch_size)
            values = self._score_batch(peptides[rows], alleles[rows], task or self.task)
            scores.append(values.cpu().numpy())
        return np.concatenate(scores)

    def predict_single(self, peptide: str, allele: str, task: str | None = None) -> float:
        """Return the score for one peptide and allele."""
        return float(self.predict_batch([peptide], [allele], task)[0])
