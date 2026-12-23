"""Shared constants from the three scheduling assignments."""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np

RULE_OUT = np.array([[1, 2, 2], [0, 1, 2], [0, 0, 1]], dtype=int)
MANUAL_GENES = np.array([10, 40, 20, 50, 80, 60, 90] * 2, dtype=float)
OUTPUT_SETS = ((0, 0, 15, 40), (25, 50, 50, 75), (60, 85, 100, 100))
BURST_MAX = 40
WAIT_MAX = 100
PRIORITY_MAX = 100
FITNESS_LAMBDA = 0.25


@dataclass(frozen=True)
class OptimizationConfig:
    population: int = 30
    evaluations: int = 1200
    runs: int = 3
    train_workloads: int = 30
    test_workloads: int = 100
    seed: int = 2026
    output_resolution: int = 201


@dataclass(frozen=True)
class ANNConfig:
    hidden_sizes: tuple[int, ...] = (10,)
    restarts: int = 3
    seed: int = 2026
    max_iter: int = 3000

