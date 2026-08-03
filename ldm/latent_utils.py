"""Phase 2: extract VAE latents and rescale them to roughly unit variance."""

import argparse
from typing import Tuple

import torch
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from .config import CFG, LATENT_STATS, Config
from .data import get_datasets
from .vae import VAE


@torch.no_grad()
def encode_batch(vae: VAE, x: torch.Tensor, sample: bool = True) -> torch.Tensor:
    """Encode images to latents, sampling the posterior or taking its mean."""
    mu, logvar = vae.encode(x)
    return vae.reparameterize(mu, logvar) if sample else mu


@torch.no_grad()
def encode_dataset(
    vae: VAE, loader, device=None, sample: bool = True, progress: bool = True
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Encode a whole split, returning latents on CPU alongside their labels."""
    device = device or CFG.device
    latents, labels = [], []
    for x, y in tqdm(loader, desc="encoding", leave=False, disable=not progress):
        latents.append(encode_batch(vae, x.to(device), sample=sample).cpu())
        labels.append(y)
    return torch.cat(latents), torch.cat(labels)


@torch.no_grad()
def compute_latent_std(
    vae: VAE, loader, device=None, sample: bool = True, progress: bool = True
) -> Tuple[float, float, int]:
    """One scalar std over every latent value in the split (all channels, positions, samples)."""
    device = device or CFG.device
    total = torch.zeros((), dtype=torch.float64, device=device)
    total_sq = torch.zeros((), dtype=torch.float64, device=device)
    count = 0
    for x, _ in tqdm(loader, desc="latent std", leave=False, disable=not progress):
        z = encode_batch(vae, x.to(device), sample=sample).double()
        total += z.sum()
        total_sq += z.pow(2).sum()
        count += z.numel()
    mean = total / count
    # Population variance over the pooled values; the mean is reported but not removed.
    var = total_sq / count - mean.pow(2)
    return float(var.clamp_min(0).sqrt()), float(mean), count


def save_latent_stats(std: float, mean: float, count: int, sample: bool) -> dict:
    stats = {"std": std, "mean": mean, "count": count, "sampled": sample}
    torch.save(stats, LATENT_STATS)
    return stats


def load_latent_stats() -> dict:
    if not LATENT_STATS.exists():
        raise FileNotFoundError(f"missing {LATENT_STATS}; run `python -m ldm.latent_utils` first")
    return torch.load(LATENT_STATS, weights_only=False)


def scale_latents(z: torch.Tensor, std: float) -> torch.Tensor:
    """z -> z / sigma, so the diffusion model sees roughly unit variance."""
    return z / std


def unscale_latents(z_hat: torch.Tensor, std: float) -> torch.Tensor:
    """Inverse of scale_latents; must be applied before decoding at inference."""
    return z_hat * std


def build_latent_stats(vae: VAE, cfg: Config = CFG, sample: bool = True, progress: bool = True) -> dict:
    """Compute sigma over the training split and persist it next to the checkpoints."""
    train_ds, _ = get_datasets()
    # Unlike the training loader this keeps drop_last=False, so sigma really is
    # computed over every training image.
    loader = DataLoader(
        train_ds, batch_size=cfg.vae.batch_size, shuffle=False, drop_last=False,
        num_workers=cfg.num_workers, pin_memory=cfg.device.type == "cuda",
    )
    std, mean, count = compute_latent_std(vae, loader, cfg.device, sample, progress)
    stats = save_latent_stats(std, mean, count, sample)
    print(f"latent sigma {std:.4f} (mean {mean:+.4f}) over {count:,} values -> {LATENT_STATS}")
    return stats


if __name__ == "__main__":
    from .train_vae import load_vae

    parser = argparse.ArgumentParser(description="Compute the global latent scaling factor")
    parser.add_argument("--mean-latent", action="store_true",
                        help="use the posterior mean instead of a posterior sample")
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args()
    build_latent_stats(load_vae(), sample=not args.mean_latent, progress=not args.quiet)
