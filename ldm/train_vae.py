"""Phase 1 training: optimise the ELBO with a linear KL warm-up."""

import argparse
import time
from dataclasses import asdict

import torch
from tqdm.auto import tqdm

from .config import CFG, VAE_CKPT, Config
from .data import get_dataloaders
from .utils import save_history, set_seed, unwrap, wrap_parallel
from .vae import VAE, kl_weight, vae_loss


@torch.no_grad()
def evaluate(model: VAE, loader, beta: float, device) -> dict:
    """Average ELBO terms over the validation split."""
    model.eval()
    totals = {"loss": 0.0, "recon": 0.0, "kl": 0.0}
    n = 0
    for x, _ in loader:
        x = x.to(device, non_blocking=True)
        x_hat, mu, logvar, _ = model(x)
        loss, recon, kl = vae_loss(x_hat, x, mu, logvar, beta)
        bs = x.size(0)
        totals["loss"] += loss.item() * bs
        totals["recon"] += recon.item() * bs
        totals["kl"] += kl.item() * bs
        n += bs
    return {k: v / n for k, v in totals.items()}


def train_vae(cfg: Config = CFG, epochs: int = None, progress: bool = True) -> dict:
    """Train the VAE, checkpoint the best epoch, and return the loss history."""
    set_seed(cfg.seed)
    device = cfg.device
    epochs = epochs or cfg.vae.epochs

    train_loader, val_loader = get_dataloaders(
        batch_size=cfg.vae.batch_size, num_workers=cfg.num_workers, seed=cfg.seed
    )
    model = wrap_parallel(VAE(cfg.vae).to(device), cfg)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.vae.lr)

    history = {"train_loss": [], "train_recon": [], "train_kl": [],
               "val_loss": [], "val_recon": [], "val_kl": [], "beta": []}
    best_val = float("inf")

    for epoch in range(epochs):
        beta = kl_weight(epoch, cfg.vae)
        model.train()
        running = {"loss": 0.0, "recon": 0.0, "kl": 0.0}
        n = 0
        t0 = time.time()

        iterator = tqdm(train_loader, desc=f"vae epoch {epoch + 1}/{epochs}", leave=False,
                        disable=not progress)
        for x, _ in iterator:
            x = x.to(device, non_blocking=True)
            x_hat, mu, logvar, _ = model(x)
            loss, recon, kl = vae_loss(x_hat, x, mu, logvar, beta)

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.vae.grad_clip)
            optimizer.step()

            bs = x.size(0)
            running["loss"] += loss.item() * bs
            running["recon"] += recon.item() * bs
            running["kl"] += kl.item() * bs
            n += bs

        train_stats = {k: v / n for k, v in running.items()}
        val_stats = evaluate(model, val_loader, beta, device)

        history["beta"].append(beta)
        for k in ("loss", "recon", "kl"):
            history[f"train_{k}"].append(train_stats[k])
            history[f"val_{k}"].append(val_stats[k])

        print(
            f"epoch {epoch + 1:3d}/{epochs} | beta {beta:.3f} | "
            f"train recon {train_stats['recon']:7.3f} kl {train_stats['kl']:7.3f} | "
            f"val recon {val_stats['recon']:7.3f} kl {val_stats['kl']:7.3f} | "
            f"{time.time() - t0:.1f}s",
            flush=True,
        )

        # Select on reconstruction quality: that is what the diffusion stage depends on.
        if val_stats["recon"] < best_val:
            best_val = val_stats["recon"]
            # Always store unwrapped weights so a checkpoint is portable between
            # single- and multi-GPU runs.
            torch.save(
                {"model": unwrap(model).state_dict(), "config": asdict(cfg.vae),
                 "epoch": epoch, "val_recon": best_val},
                VAE_CKPT,
            )

    save_history(history, "vae")
    print(f"best val recon {best_val:.4f} -> {VAE_CKPT}")
    return history


def load_vae(cfg: Config = CFG, device=None) -> VAE:
    """Restore the trained VAE in eval mode with gradients disabled."""
    device = device or cfg.device
    if not VAE_CKPT.exists():
        raise FileNotFoundError(f"missing {VAE_CKPT}; run `python -m ldm.train_vae` first")
    ckpt = torch.load(VAE_CKPT, map_location=device)
    model = VAE(cfg.vae).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval().requires_grad_(False)
    return model


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train the MNIST VAE")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--quiet", action="store_true", help="disable per-batch progress bars")
    args = parser.parse_args()
    train_vae(epochs=args.epochs, progress=not args.quiet)
