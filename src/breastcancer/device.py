"""Device selection and seeding.

One place decides where tensors live: CUDA (Colab GPU) -> Apple MPS -> CPU.
Mixed precision is only used on CUDA (see ``training/loop.py``).
"""

from __future__ import annotations

import os
import random

import numpy as np
import torch


def get_device(preferred: str | None = None) -> torch.device:
    """Return the best available device.

    Args:
        preferred: ``"cpu"``, ``"cuda"`` or ``"mps"`` to force a device, or ``None`` /
            ``"auto"`` to pick automatically in the order CUDA -> MPS -> CPU.
    """
    if preferred and preferred != "auto":
        return torch.device(preferred)
    if torch.cuda.is_available():
        return torch.device("cuda")
    mps_backend = getattr(torch.backends, "mps", None)
    if mps_backend is not None and mps_backend.is_available():
        # Let PyTorch run ops that MPS does not support on the CPU instead of crashing.
        os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
        return torch.device("mps")
    return torch.device("cpu")


def seed_everything(seed: int) -> None:
    """Seed every random number generator we use, so runs are reproducible."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    # Reproducibility over speed: cuDNN must not pick algorithms non-deterministically.
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
