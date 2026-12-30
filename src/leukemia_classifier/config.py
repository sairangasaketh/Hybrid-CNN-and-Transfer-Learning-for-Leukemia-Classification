"""Shared defaults for data loading and model training."""

from dataclasses import dataclass


@dataclass(frozen=True)
class TrainingConfig:
    image_size: int = 224
    batch_size: int = 32
    epochs: int = 10
    validation_split: float = 0.2
    learning_rate: float = 1e-4
    seed: int = 42
