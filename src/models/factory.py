"""Construct models from checkpoint configurations."""
from torch import nn

from src.utils.config import ExperimentConfig


def get_model(config: ExperimentConfig, *, task: str | None = None) -> nn.Module:
    """Use the explicit single-task loader ID when supplied, otherwise the checkpoint task."""
    from .base_model import BaseModel, MultiTaskModel
    from .cleavage_model import CleavageModel
    from .attention_pool_model import AttentionPoolModel

    tasks = getattr(config.data, "tasks", [])
    is_mtl = getattr(config.training, "use_mtl", False)
    peptide_only = {"CTERM_CLEAVAGE", "NTERM_CLEAVAGE", "TAP"}
    loader_task = task or (tasks[0] if tasks else None)
    if not is_mtl and loader_task in peptide_only:
        return CleavageModel(config.model)
    if is_mtl:
        if any(task in peptide_only | {"STAB"} for task in tasks):
            raise NotImplementedError("Cleavage, TAP, and STAB require separate models.")
        return MultiTaskModel(config.model, tasks=tasks)

    encoder = getattr(config.model.peptide_encoder, "type", "")
    if encoder == "iplm_imm":
        return AttentionPoolModel(config.model)
    if encoder == "iplm_pair":
        raise NotImplementedError("Encoder 'iplm_pair' is unavailable; use 'iplm_imm'.")
    return BaseModel(config.model)
