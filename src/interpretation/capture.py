"""Recompute gated factors in a forward hook without changing the model's output."""
from __future__ import annotations

from dataclasses import dataclass

import torch

from src.models.pair.pairformer import TriangleMultiplication


@dataclass(frozen=True)
class TriangleFactors:
    """One block's gated factors, its pair mask and the update it returned."""

    a: torch.Tensor
    b: torch.Tensor
    pair_mask: torch.Tensor
    output: torch.Tensor

    def node_mask(self, batch_index: int = 0) -> torch.Tensor:
        """Tokens this input actually used, derived from the pair mask."""
        return self.pair_mask[batch_index, ..., 0].bool().any(dim=0)


class TriangleCapture:
    """Record the factors of every triangle block in `model`, in forward order."""

    def __init__(self, model: torch.nn.Module):
        blocks = [m for m in model.modules() if isinstance(m, TriangleMultiplication)]
        if not blocks:
            raise ValueError("model contains no TriangleMultiplication block")
        self.factors: list[TriangleFactors] = []
        self._handles = [b.register_forward_hook(self._hook) for b in blocks]

    def _hook(self, module, inputs, output):
        if len(inputs) < 2:
            raise RuntimeError("triangle block was called without its pair mask")
        z, pair_mask = inputs[:2]
        x = module.norm_in(z)
        a = torch.sigmoid(module.gate_a(x)) * module.lin_a(x) * pair_mask
        b = torch.sigmoid(module.gate_b(x)) * module.lin_b(x) * pair_mask
        factors = TriangleFactors(a.detach(), b.detach(), pair_mask.detach(), output.detach())
        self.factors.append(factors)

    def clear(self) -> None:
        self.factors.clear()

    def close(self) -> None:
        for handle in self._handles:
            handle.remove()
        self._handles.clear()

    def __enter__(self) -> "TriangleCapture":
        return self

    def __exit__(self, *_exc) -> None:
        self.close()
