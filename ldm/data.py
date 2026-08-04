"""MNIST loading, padded from 28x28 to 32x32 so the encoder can halve three times."""

from typing import Tuple

import torch
from torch.utils.data import DataLoader, Dataset
from torchvision import datasets, transforms

from .config import DATA_DIR, CFG

# Zero padding matches the MNIST background, so it adds no spurious structure.
TRANSFORM = transforms.Compose([
    transforms.ToTensor(),          # -> [0, 1], shape (1, 28, 28)
    transforms.Pad(2, fill=0),      # -> (1, 32, 32)
])


def get_datasets(download: bool = True) -> Tuple[Dataset, Dataset]:
    """MNIST train split and the held-out test split used for validation."""
    train = datasets.MNIST(str(DATA_DIR), train=True, download=download, transform=TRANSFORM)
    val = datasets.MNIST(str(DATA_DIR), train=False, download=download, transform=TRANSFORM)
    return train, val


def get_dataloaders(
    batch_size: int = None,
    num_workers: int = 0,
    seed: int = None,
    download: bool = True,
) -> Tuple[DataLoader, DataLoader]:
    """Shuffled train loader and deterministic validation loader."""
    batch_size = batch_size or CFG.vae.batch_size
    seed = CFG.seed if seed is None else seed

    train_ds, val_ds = get_datasets(download=download)
    generator = torch.Generator().manual_seed(seed)

    worker_opts = {"persistent_workers": True} if num_workers > 0 else {}
    pin_memory = CFG.device.type == "cuda"

    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True, drop_last=True,
        num_workers=num_workers, generator=generator, pin_memory=pin_memory,
        **worker_opts,
    )
    val_loader = DataLoader(
        val_ds, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=pin_memory,
        **worker_opts,
    )
    return train_loader, val_loader


def fixed_val_batch(n: int = 8, seed: int = None) -> Tuple[torch.Tensor, torch.Tensor]:
    """A reproducible batch of unseen digits, one per class where possible."""
    seed = CFG.seed if seed is None else seed
    _, val_ds = get_datasets()

    # Take the first occurrence of each digit, then pad out with the earliest
    # remaining samples so the batch size is exactly n.
    targets = val_ds.targets
    chosen = []
    for digit in range(min(n, 10)):
        chosen.append(int((targets == digit).nonzero()[0]))
    idx = 0
    while len(chosen) < n:
        if idx not in chosen:
            chosen.append(idx)
        idx += 1

    images = torch.stack([val_ds[i][0] for i in chosen])
    labels = torch.tensor([val_ds[i][1] for i in chosen])
    return images, labels
