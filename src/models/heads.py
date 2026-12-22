"""
Task-specific classification heads.
"""
import torch
import torch.nn as nn
from typing import List


class ClassificationHead(nn.Module):
    """Binary classification head."""

    def __init__(
        self,
        input_dim: int,
        hidden_dims: List[int] = [128, 64],
        dropout: float = 0.3,
        use_batch_norm: bool = True
    ):
        """
        Initialize classification head.

        Args:
            input_dim: Input dimension
            hidden_dims: List of hidden layer dimensions
            dropout: Dropout rate
            use_batch_norm: Whether to use batch normalization
        """
        super().__init__()

        layers = []
        prev_dim = input_dim

        for hidden_dim in hidden_dims:
            layers.append(nn.Linear(prev_dim, hidden_dim))
            if use_batch_norm:
                layers.append(nn.BatchNorm1d(hidden_dim))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(dropout))
            prev_dim = hidden_dim

        layers.append(nn.Linear(prev_dim, 1))

        self.head = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (batch_size, input_dim)

        Returns:
            logits: (batch_size, 1)
        """
        return self.head(x)


class MultiTaskHead(nn.Module):
    """One classification head per task for multi-task checkpoints."""

    def __init__(
        self,
        input_dim: int,
        tasks: List[str] = ["BA", "EL_SA", "IMM"],
        hidden_dims: List[int] = [128, 64],
        dropout: float = 0.3,
        use_batch_norm: bool = True
    ):
        """
        Initialize multi-task heads.

        Args:
            input_dim: Input dimension from shared backbone
            tasks: List of task names
            hidden_dims: Hidden dimensions for each head
            dropout: Dropout rate
            use_batch_norm: Whether to use batch normalization
        """
        super().__init__()

        self.tasks = tasks
        self.heads = nn.ModuleDict({
            task: ClassificationHead(
                input_dim=input_dim,
                hidden_dims=hidden_dims,
                dropout=dropout,
                use_batch_norm=use_batch_norm
            )
            for task in tasks
        })

    def forward(self, x: torch.Tensor, task: str) -> torch.Tensor:
        """
        Forward pass for specific task.

        Args:
            x: (batch_size, input_dim)
            task: Task name

        Returns:
            logits: (batch_size, 1)
        """
        if task not in self.heads:
            raise ValueError(f"Unknown task: {task}. Available tasks: {self.tasks}")

        return self.heads[task](x)

    def forward_all(self, x: torch.Tensor) -> dict:
        """
        Forward pass for all tasks.

        Args:
            x: (batch_size, input_dim)

        Returns:
            Dictionary of {task: logits}
        """
        return {task: head(x) for task, head in self.heads.items()}
