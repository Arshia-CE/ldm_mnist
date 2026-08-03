"""Phase 4 training: fit the noise-prediction U-Net on scaled VAE latents."""

import argparse
import time
from dataclasses import asdict

import torch
from tqdm.auto import tqdm

from .config import CFG, UNET_CKPT, Config
from .data import get_dataloaders
from .diffusion import GaussianDiffusion
from .latent_utils import encode_batch, load_latent_stats, scale_latents
from .train_vae import load_vae
from .unet import TinyUNet
from .utils import EMA, save_history, set_seed, unwrap, wrap_parallel
from .vae import VAE


def _encode_scaled(vae: VAE, x: torch.Tensor, std: float) -> torch.Tensor:
    """Image batch -> posterior sample -> unit-variance latent."""
    return scale_latents(encode_batch(vae, x, sample=True), std)


@torch.no_grad()
def evaluate(model, diffusion, vae, loader, std, device, seed) -> float:
    """Average L_simple over the validation split with a fixed seed for comparability."""
    model.eval()
    set_seed(seed)
    total, n = 0.0, 0
    for x, y in loader:
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        z0 = _encode_scaled(vae, x, std)
        loss = diffusion.training_loss(model, z0, y)
        total += loss.item() * x.size(0)
        n += x.size(0)
    return total / n


def train_ldm(cfg: Config = CFG, epochs: int = None, progress: bool = True) -> dict:
    """Train the conditional U-Net in latent space and checkpoint it each epoch."""
    set_seed(cfg.seed)
    device = cfg.device
    epochs = epochs or cfg.diffusion.epochs

    vae = load_vae(cfg, device)
    std = load_latent_stats()["std"]
    train_loader, val_loader = get_dataloaders(
        batch_size=cfg.diffusion.batch_size, num_workers=cfg.num_workers, seed=cfg.seed
    )

    model = wrap_parallel(TinyUNet(cfg.unet, cfg.cond).to(device), cfg)
    diffusion = GaussianDiffusion(cfg.diffusion).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.diffusion.lr)
    # EMA tracks the unwrapped module, so its keys never carry a "module." prefix.
    ema = EMA(unwrap(model), cfg.diffusion.ema_decay)

    history = {"train_loss": [], "val_loss": [], "latent_std": std}
    best = float("inf")

    for epoch in range(epochs):
        model.train()
        running, n = 0.0, 0
        t0 = time.time()

        iterator = tqdm(train_loader, desc=f"ldm epoch {epoch + 1}/{epochs}", leave=False,
                        disable=not progress)
        for x, y in iterator:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            z0 = _encode_scaled(vae, x, std)
            loss = diffusion.training_loss(model, z0, y)

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.diffusion.grad_clip)
            optimizer.step()
            ema.update(unwrap(model))

            running += loss.item() * x.size(0)
            n += x.size(0)

        train_loss = running / n
        val_loss = evaluate(model, diffusion, vae, val_loader, std, device, cfg.seed)
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        best = min(best, val_loss)

        print(f"epoch {epoch + 1:3d}/{epochs} | train {train_loss:.5f} | val {val_loss:.5f} | "
              f"{time.time() - t0:.1f}s", flush=True)

        # Saved every epoch so the file is always the latest state; EMA weights are
        # what sampling uses.
        torch.save(
            {"model": unwrap(model).state_dict(), "ema": ema.state_dict(),
             "unet_config": asdict(cfg.unet), "cond_config": asdict(cfg.cond),
             "diffusion_config": asdict(cfg.diffusion),
             "latent_std": std, "epoch": epoch, "val_loss": val_loss},
            UNET_CKPT,
        )

    save_history(history, "ldm")
    print(f"best val loss {best:.5f} -> {UNET_CKPT}")
    return history


def load_ldm(cfg: Config = CFG, device=None, use_ema: bool = True):
    """Restore the U-Net (EMA weights by default) together with its diffusion process."""
    device = device or cfg.device
    if not UNET_CKPT.exists():
        raise FileNotFoundError(f"missing {UNET_CKPT}; run `python -m ldm.train_ldm` first")
    ckpt = torch.load(UNET_CKPT, map_location=device)
    model = TinyUNet(cfg.unet, cfg.cond).to(device)
    model.load_state_dict(ckpt["ema"] if use_ema else ckpt["model"])
    model.eval().requires_grad_(False)
    diffusion = GaussianDiffusion(cfg.diffusion).to(device)
    return model, diffusion, ckpt


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train the latent diffusion U-Net")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args()
    train_ldm(epochs=args.epochs, progress=not args.quiet)
