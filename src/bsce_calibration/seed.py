"""Reproducibility utilities for fixing random seeds across libraries."""

from __future__ import annotations

import logging
import os
import random

import numpy as np
import torch

logger = logging.getLogger(__name__)


def seed_everything(seed: int, deterministic: bool = True) -> None:
    """Fix random seeds for Python, NumPy, PyTorch, and CUDA.

    Args:
        seed: Non-negative integer seed value.
        deterministic: If ``True``, configures CuDNN for deterministic execution
            and disables benchmarking.
    """
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.deterministic = deterministic
        torch.backends.cudnn.benchmark = not deterministic

    logger.debug(
        "Global random seed set to %d (deterministic=%s).", seed, deterministic
    )


def seed_worker(worker_id: int) -> None:
    """Seed a PyTorch DataLoader worker deterministically.

    Args:
        worker_id: Worker index assigned by PyTorch DataLoader.
    """
    worker_seed = torch.initial_seed() % (2**32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def make_generator(seed: int) -> torch.Generator:
    """Create a seeded CPU ``torch.Generator`` for reproducible shuffling.

    Args:
        seed: Integer seed value.

    Returns:
        Initialized ``torch.Generator`` instance.
    """
    generator = torch.Generator()
    generator.manual_seed(seed)
    return generator
