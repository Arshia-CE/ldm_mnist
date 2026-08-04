"""Reproducibility helpers and small shared utilities."""

import json
import random
from pathlib import Path

import numpy as np
import torch

from .config import HISTORY_DIR


def set_seed(seed: int, deterministic: bool = True) -> None:
    """Seed python, numpy and torch (all devices)."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def seeded_generator(seed: int, device) -> torch.Generator:
    """A standalone RNG so sampling is reproducible without touching global state."""
    g = torch.Generator(device=device)
    g.manual_seed(seed)
    return g


def count_parameters(module: torch.nn.Module, trainable_only: bool = False) -> int:
    """Parameter count. Counts every parameter by default, so a frozen model
    still reports its true size rather than zero."""
    params = module.parameters()
    if trainable_only:
        params = (p for p in params if p.requires_grad)
    return sum(p.numel() for p in params)


def unwrap(model: torch.nn.Module) -> torch.nn.Module:
    """The underlying module, whether or not it is wrapped for multi-GPU."""
    return model.module if isinstance(model, torch.nn.DataParallel) else model


def wrap_parallel(model: torch.nn.Module, cfg) -> torch.nn.Module:
    """Optionally split each batch over all visible GPUs.

    DataParallel rather than DDP because Kaggle/Colab notebooks run in a single
    process. Safe here only because the models contain no BatchNorm - GroupNorm
    and LayerNorm compute per-replica statistics that need no synchronisation.
    """
    n = torch.cuda.device_count()
    if not (cfg.multi_gpu and cfg.device.type == "cuda" and n > 1):
        return model
    names = ", ".join(torch.cuda.get_device_name(i) for i in range(n))
    print(f"DataParallel across {n} GPUs ({names})")
    return torch.nn.DataParallel(model)


def save_history(history: dict, name: str) -> Path:
    """Persist a training-loss history as JSON."""
    path = HISTORY_DIR / f"{name}.json"
    path.write_text(json.dumps(history, indent=2))
    return path


def load_history(name: str) -> dict:
    path = HISTORY_DIR / f"{name}.json"
    if not path.exists():
        raise FileNotFoundError(f"no history at {path}; run the corresponding training first")
    return json.loads(path.read_text())


class EMA:
    """Exponential moving average of model parameters, used for sampling."""

    def __init__(self, model: torch.nn.Module, decay: float):
        self.decay = decay
        self.shadow = {k: v.detach().clone() for k, v in model.state_dict().items()}

    @torch.no_grad()
    def update(self, model: torch.nn.Module) -> None:
        for k, v in model.state_dict().items():
            if v.dtype.is_floating_point:
                self.shadow[k].mul_(self.decay).add_(v.detach(), alpha=1.0 - self.decay)
            else:
                self.shadow[k].copy_(v)

    def state_dict(self) -> dict:
        return self.shadow
