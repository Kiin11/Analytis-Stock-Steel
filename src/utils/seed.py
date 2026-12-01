"""Global reproducibility seed helpers."""

from __future__ import annotations

import os
import random

import numpy as np

GLOBAL_SEED: int = 42


def set_global_seed(seed: int = GLOBAL_SEED) -> None:
    """Fix random seeds across Python, NumPy, and PyTorch (if installed).

    Args:
        seed: Deterministic random seed (defaults to ``GLOBAL_SEED = 42``).
    """
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)

    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
        if hasattr(torch.backends, "cudnn"):
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
    except ImportError:
        pass
