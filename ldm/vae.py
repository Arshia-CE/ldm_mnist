"""Phase 1: convolutional VAE compressing 1x32x32 images into a 4x4x4 latent."""

from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import VAEConfig

LOGVAR_MIN, LOGVAR_MAX = -30.0, 20.0


def _norm(channels: int) -> nn.GroupNorm:
    return nn.GroupNorm(num_groups=min(8, channels), num_channels=channels)


class Encoder(nn.Module):
    """Three stride-2 stages: 32 -> 16 -> 8 -> 4, then a head producing mu and logvar."""

    def __init__(self, cfg: VAEConfig):
        super().__init__()
        layers = []
        in_ch = cfg.in_channels
        for ch in cfg.hidden_channels:
            layers += [nn.Conv2d(in_ch, ch, kernel_size=4, stride=2, padding=1), _norm(ch), nn.SiLU()]
            in_ch = ch
        self.body = nn.Sequential(*layers)
        # 2 * latent_channels: the two halves are the posterior mean and log-variance.
        self.head = nn.Conv2d(in_ch, 2 * cfg.latent_channels, kernel_size=3, padding=1)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        mu, logvar = self.head(self.body(x)).chunk(2, dim=1)
        return mu, logvar.clamp(LOGVAR_MIN, LOGVAR_MAX)


class Decoder(nn.Module):
    """Mirror of the encoder: 4 -> 8 -> 16 -> 32 with a sigmoid output in [0, 1]."""

    def __init__(self, cfg: VAEConfig):
        super().__init__()
        rev = list(reversed(cfg.hidden_channels))
        self.conv_in = nn.Sequential(
            nn.Conv2d(cfg.latent_channels, rev[0], kernel_size=3, padding=1), _norm(rev[0]), nn.SiLU()
        )
        layers = []
        in_ch = rev[0]
        for i in range(len(rev)):
            out_ch = rev[i + 1] if i + 1 < len(rev) else rev[-1]
            layers += [
                nn.ConvTranspose2d(in_ch, out_ch, kernel_size=4, stride=2, padding=1),
                _norm(out_ch),
                nn.SiLU(),
            ]
            in_ch = out_ch
        self.body = nn.Sequential(*layers)
        self.conv_out = nn.Conv2d(in_ch, cfg.in_channels, kernel_size=3, padding=1)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.conv_out(self.body(self.conv_in(z))))


class VAE(nn.Module):
    """Convolutional VAE with a diagonal Gaussian posterior over a 4x4x4 latent."""

    def __init__(self, cfg: VAEConfig = None):
        super().__init__()
        self.cfg = cfg or VAEConfig()
        self.encoder = Encoder(self.cfg)
        self.decoder = Decoder(self.cfg)

    def encode(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.encoder(x)

    @staticmethod
    def reparameterize(mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        return mu + torch.randn_like(mu) * torch.exp(0.5 * logvar)

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        return self.decoder(z)

    def forward(self, x: torch.Tensor):
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        return self.decode(z), mu, logvar, z


def vae_loss(
    x_hat: torch.Tensor,
    x: torch.Tensor,
    mu: torch.Tensor,
    logvar: torch.Tensor,
    beta: float,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """ELBO as L_recon + beta * L_KL, each summed over dims and averaged over the batch."""
    recon = F.mse_loss(x_hat, x, reduction="none").flatten(1).sum(1).mean()
    # KL( N(mu, sigma^2) || N(0, I) ) in closed form.
    kl = (0.5 * (mu.pow(2) + logvar.exp() - 1.0 - logvar)).flatten(1).sum(1).mean()
    return recon + beta * kl, recon, kl


def kl_weight(epoch: int, cfg: VAEConfig) -> float:
    """Linear KL warm-up over the first epochs to avoid posterior collapse."""
    if cfg.kl_warmup_epochs <= 0:
        return cfg.beta
    return cfg.beta * min(1.0, (epoch + 1) / cfg.kl_warmup_epochs)
