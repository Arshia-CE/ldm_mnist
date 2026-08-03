"""Phases 4 and 5: the DDPM forward process, the training objective, and CFG sampling."""

from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm.auto import tqdm

from .conditioning import drop_to_null, null_labels
from .config import CFG, DiffusionConfig


def _gather(values: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
    """Pick one scalar per batch element and shape it for broadcasting over (B, C, H, W)."""
    return values.gather(0, t).view(-1, 1, 1, 1)


class GaussianDiffusion(nn.Module):
    """Linear-beta DDPM in latent space, with classifier-free guidance."""

    def __init__(self, cfg: DiffusionConfig = None):
        super().__init__()
        self.cfg = cfg or DiffusionConfig()
        T = self.cfg.timesteps

        betas = torch.linspace(self.cfg.beta_start, self.cfg.beta_end, T, dtype=torch.float64)
        alphas = 1.0 - betas
        alphas_cumprod = torch.cumprod(alphas, dim=0)
        # alpha_bar_{t-1}, with alpha_bar_{-1} := 1 so the t=0 posterior variance is 0.
        alphas_cumprod_prev = torch.cat([torch.ones(1, dtype=torch.float64), alphas_cumprod[:-1]])

        posterior_var = betas * (1.0 - alphas_cumprod_prev) / (1.0 - alphas_cumprod)
        sigma = posterior_var.sqrt() if self.cfg.posterior_sigma == "beta_tilde" else betas.sqrt()

        for name, tensor in {
            "betas": betas,
            "alphas": alphas,
            "alphas_cumprod": alphas_cumprod,
            "sqrt_alphas_cumprod": alphas_cumprod.sqrt(),
            "sqrt_one_minus_alphas_cumprod": (1.0 - alphas_cumprod).sqrt(),
            "sqrt_recip_alphas": alphas.rsqrt(),
            "posterior_sigma": sigma,
        }.items():
            self.register_buffer(name, tensor.float(), persistent=False)

    @property
    def timesteps(self) -> int:
        return self.cfg.timesteps

    # ----------------------------------------------------------------- forward
    def q_sample(self, z0: torch.Tensor, t: torch.Tensor, noise: torch.Tensor = None) -> torch.Tensor:
        """z_t = sqrt(alpha_bar_t) z_0 + sqrt(1 - alpha_bar_t) eps, in closed form."""
        noise = torch.randn_like(z0) if noise is None else noise
        return (_gather(self.sqrt_alphas_cumprod, t) * z0
                + _gather(self.sqrt_one_minus_alphas_cumprod, t) * noise)

    def training_loss(self, model: nn.Module, z0: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        """L_simple: MSE between the true noise and the network's prediction."""
        b = z0.size(0)
        t = torch.randint(0, self.timesteps, (b,), device=z0.device)
        noise = torch.randn_like(z0)
        z_t = self.q_sample(z0, t, noise)
        # Joint conditional/unconditional training: some labels become the null token.
        labels = drop_to_null(labels, self.cfg.p_drop)
        eps_pred, _ = model(z_t, t, labels)
        return F.mse_loss(eps_pred, noise)

    # ----------------------------------------------------------------- reverse
    def guided_eps(
        self,
        model: nn.Module,
        z: torch.Tensor,
        t: torch.Tensor,
        labels: torch.Tensor,
        guidance_scale: float,
        return_attn: bool = False,
    ) -> Tuple[torch.Tensor, Optional[Dict[str, torch.Tensor]]]:
        """eps_uncond + w * (eps_cond - eps_uncond), both passes done in one batched call."""
        b = z.size(0)
        both = torch.cat([labels, null_labels(b, z.device)])
        eps, maps = model(torch.cat([z, z]), torch.cat([t, t]), both, return_attn=return_attn)
        eps_cond, eps_uncond = eps.chunk(2)
        guided = eps_uncond + guidance_scale * (eps_cond - eps_uncond)
        if return_attn and maps is not None:
            # Keep only the conditional half of each attention matrix.
            maps = {k: v.chunk(2)[0] for k, v in maps.items()}
        return guided, maps

    @torch.no_grad()
    def sample(
        self,
        model: nn.Module,
        labels: torch.Tensor,
        guidance_scale: float = None,
        generator: torch.Generator = None,
        record_trajectory: bool = False,
        capture_attn_at: int = None,
        progress: bool = False,
    ):
        """Ancestral sampling from z_T ~ N(0, I) down to z_0, returning the scaled latent."""
        model.eval()
        device = next(model.parameters()).device
        guidance_scale = CFG.sampling.guidance_scale if guidance_scale is None else guidance_scale

        b = labels.size(0)
        shape = (b, *CFG.latent_shape)
        z = torch.randn(shape, device=device, generator=generator)

        trajectory: List[Tuple[int, torch.Tensor]] = [(self.timesteps, z.clone())] if record_trajectory else []
        attn_maps = None

        steps = reversed(range(self.timesteps))
        for i in tqdm(steps, total=self.timesteps, desc="sampling", disable=not progress, leave=False):
            t = torch.full((b,), i, device=device, dtype=torch.long)
            want_attn = capture_attn_at is not None and i == capture_attn_at
            eps, maps = self.guided_eps(model, z, t, labels, guidance_scale, return_attn=want_attn)
            if want_attn:
                attn_maps = maps

            mean = _gather(self.sqrt_recip_alphas, t) * (
                z - _gather(self.betas, t) / _gather(self.sqrt_one_minus_alphas_cumprod, t) * eps
            )
            if i > 0:
                noise = torch.randn(shape, device=device, generator=generator)
                z = mean + _gather(self.posterior_sigma, t) * noise
            else:
                z = mean   # no noise is added on the final step

            if record_trajectory:
                trajectory.append((i, z.clone()))

        if record_trajectory or capture_attn_at is not None:
            return z, trajectory, attn_maps
        return z
