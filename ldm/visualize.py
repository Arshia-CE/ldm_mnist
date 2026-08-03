"""Every figure required by the report, saved to outputs/figures."""

from typing import Dict, List, Sequence, Tuple

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.colors import LinearSegmentedColormap

from .config import CFG, FIGURE_DIR, NUM_CLASSES
from .data import fixed_val_batch
from .latent_utils import unscale_latents
from .utils import load_history, seeded_generator

# --------------------------------------------------------------------------- #
# Styling: one blue/orange categorical pair, recessive chrome, light surface
# (the report is printed on white). Validated for CVD separation.
# --------------------------------------------------------------------------- #
SURFACE = "#ffffff"
INK, INK_MUTED, GRID, AXIS = "#0b0b0b", "#898781", "#e1e0d9", "#c3c2b7"
SERIES = {"train": "#2a78d6", "val": "#eb6834"}

# Blue sequential ramp, light -> dark, for the attention heatmap.
SEQUENTIAL = LinearSegmentedColormap.from_list("ldm_blue", [
    "#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b",
])

_STYLE = {
    "figure.facecolor": SURFACE,
    "axes.facecolor": SURFACE,
    "savefig.facecolor": SURFACE,
    "font.family": "sans-serif",
    "font.sans-serif": ["Segoe UI", "DejaVu Sans", "sans-serif"],
    "text.color": INK,
    "axes.labelcolor": INK,
    "axes.edgecolor": AXIS,
    "axes.linewidth": 0.8,
    "axes.grid": True,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "grid.color": GRID,
    "grid.linewidth": 0.8,
    "xtick.color": INK_MUTED,
    "ytick.color": INK_MUTED,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.frameon": False,
    "lines.linewidth": 2.0,
}


def use_style() -> None:
    mpl.rcParams.update(_STYLE)


def _save(fig: plt.Figure, name: str, save: bool):
    if save:
        path = FIGURE_DIR / f"{name}.png"
        fig.savefig(path, dpi=200, bbox_inches="tight")
        print(f"saved {path}")
    return fig


def _img(t: torch.Tensor) -> np.ndarray:
    """(1, H, W) or (H, W) tensor -> clipped HxW array for imshow."""
    return t.detach().squeeze().float().clamp(0, 1).cpu().numpy()


def _blank(ax) -> None:
    ax.set_xticks([])
    ax.set_yticks([])
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)


def _decode(vae, z_scaled: torch.Tensor, std: float) -> torch.Tensor:
    """Undo the latent scaling, then decode back to pixels."""
    return vae.decode(unscale_latents(z_scaled, std))


# --------------------------------------------------------------------------- #
# 1. VAE reconstructions on unseen validation digits
# --------------------------------------------------------------------------- #
@torch.no_grad()
def plot_vae_reconstructions(vae, n: int = 10, save: bool = True) -> plt.Figure:
    """Original vs reconstruction for held-out digits, proving latent integrity."""
    use_style()
    x, labels = fixed_val_batch(n)
    x = x.to(CFG.device)
    mu, _ = vae.encode(x)
    recon = vae.decode(mu)          # posterior mean: the deterministic reconstruction

    fig, axes = plt.subplots(2, n, figsize=(1.05 * n, 2.5))
    for i in range(n):
        axes[0, i].imshow(_img(x[i]), cmap="gray", vmin=0, vmax=1)
        axes[1, i].imshow(_img(recon[i]), cmap="gray", vmin=0, vmax=1)
        axes[0, i].set_title(str(int(labels[i])), fontsize=10, color=INK_MUTED, pad=4)
        _blank(axes[0, i])
        _blank(axes[1, i])
    axes[0, 0].set_ylabel("original", fontsize=10, color=INK)
    axes[1, 0].set_ylabel("reconstruction", fontsize=10, color=INK)

    mse = (recon - x).pow(2).flatten(1).sum(1).mean().item()
    fig.suptitle(f"VAE reconstructions on unseen validation digits  ·  mean MSE {mse:.2f}",
                 fontsize=12, color=INK, y=1.04)
    fig.tight_layout()
    return _save(fig, "vae_reconstructions", save)


# --------------------------------------------------------------------------- #
# 2. Class-conditional generation grid
# --------------------------------------------------------------------------- #
@torch.no_grad()
def plot_conditional_grid(
    model, diffusion, vae, std: float,
    samples_per_class: int = 8, guidance_scale: float = None, seed: int = 0, save: bool = True,
) -> plt.Figure:
    """One row per digit 0-9, sampled at a fixed guidance scale."""
    use_style()
    guidance_scale = CFG.sampling.guidance_scale if guidance_scale is None else guidance_scale

    labels = torch.arange(NUM_CLASSES, device=CFG.device).repeat_interleave(samples_per_class)
    z = diffusion.sample(model, labels, guidance_scale=guidance_scale,
                         generator=seeded_generator(seed, CFG.device))
    imgs = _decode(vae, z, std).view(NUM_CLASSES, samples_per_class, 1, 32, 32)

    fig, axes = plt.subplots(NUM_CLASSES, samples_per_class,
                             figsize=(1.0 * samples_per_class, 1.0 * NUM_CLASSES))
    for r in range(NUM_CLASSES):
        for c in range(samples_per_class):
            axes[r, c].imshow(_img(imgs[r, c]), cmap="gray", vmin=0, vmax=1)
            _blank(axes[r, c])
        axes[r, 0].set_ylabel(str(r), fontsize=11, color=INK, rotation=0,
                              labelpad=12, va="center")
    fig.suptitle(f"Class-conditional samples  ·  guidance scale w = {guidance_scale:g}",
                 fontsize=12, color=INK, y=1.005)
    fig.tight_layout()
    return _save(fig, "conditional_grid", save)


# --------------------------------------------------------------------------- #
# 3. Classifier-free guidance sweep
# --------------------------------------------------------------------------- #
@torch.no_grad()
def plot_cfg_sweep(
    model, diffusion, vae, std: float,
    scales: Sequence[float] = None, seed: int = 0, save: bool = True,
) -> plt.Figure:
    """One row per guidance scale, sharing the same noise so differences isolate w."""
    use_style()
    scales = CFG.sampling.cfg_sweep if scales is None else scales
    labels = torch.arange(NUM_CLASSES, device=CFG.device)

    rows = []
    for w in scales:
        # Re-seeding per row fixes z_T and every injected noise, so the only
        # variable across rows is the guidance scale itself.
        z = diffusion.sample(model, labels, guidance_scale=w,
                             generator=seeded_generator(seed, CFG.device))
        rows.append(_decode(vae, z, std))

    fig, axes = plt.subplots(len(scales), NUM_CLASSES,
                             figsize=(1.0 * NUM_CLASSES, 1.05 * len(scales)))
    for r, w in enumerate(scales):
        for c in range(NUM_CLASSES):
            axes[r, c].imshow(_img(rows[r][c]), cmap="gray", vmin=0, vmax=1)
            _blank(axes[r, c])
            if r == 0:
                axes[r, c].set_title(str(c), fontsize=10, color=INK_MUTED, pad=4)
        axes[r, 0].set_ylabel(f"w = {w:g}", fontsize=10, color=INK, rotation=0,
                              labelpad=26, va="center")
    fig.suptitle("Effect of the classifier-free guidance scale (shared noise per column)",
                 fontsize=12, color=INK, y=1.01)
    fig.tight_layout()
    return _save(fig, "cfg_sweep", save)


# --------------------------------------------------------------------------- #
# 4. Denoising trajectory
# --------------------------------------------------------------------------- #
@torch.no_grad()
def plot_denoising_trajectory(
    model, diffusion, vae, std: float,
    digits: Sequence[int] = (0, 3, 5, 8), frames: int = None,
    guidance_scale: float = None, seed: int = 0, save: bool = True,
) -> plt.Figure:
    """Decode evenly spaced z_t along the reverse process, from pure noise to the digit."""
    use_style()
    frames = CFG.sampling.trajectory_frames if frames is None else frames
    guidance_scale = CFG.sampling.guidance_scale if guidance_scale is None else guidance_scale

    labels = torch.tensor(list(digits), device=CFG.device)
    _, trajectory, _ = diffusion.sample(
        model, labels, guidance_scale=guidance_scale,
        generator=seeded_generator(seed, CFG.device), record_trajectory=True,
    )

    picks = np.linspace(0, len(trajectory) - 1, frames).round().astype(int)
    fig, axes = plt.subplots(len(digits), frames, figsize=(0.85 * frames, 0.95 * len(digits)))
    for c, idx in enumerate(picks):
        t, z = trajectory[idx]
        imgs = _decode(vae, z, std)
        for r in range(len(digits)):
            axes[r, c].imshow(_img(imgs[r]), cmap="gray", vmin=0, vmax=1)
            _blank(axes[r, c])
        axes[0, c].set_title(f"t={t}", fontsize=8, color=INK_MUTED, pad=4)
    for r, d in enumerate(digits):
        axes[r, 0].set_ylabel(str(d), fontsize=11, color=INK, rotation=0, labelpad=12, va="center")

    fig.suptitle("Reverse diffusion trajectory: latents decoded at evenly spaced timesteps",
                 fontsize=12, color=INK, y=1.03)
    fig.tight_layout()
    return _save(fig, "denoising_trajectory", save)


# --------------------------------------------------------------------------- #
# 4b. Noise schedule and the forward process (context for phases 2 and 4)
# --------------------------------------------------------------------------- #
def plot_noise_schedule(diffusion, save: bool = True) -> plt.Figure:
    """The linear beta schedule and the resulting signal/noise coefficients."""
    use_style()
    t = np.arange(diffusion.timesteps)
    betas = diffusion.betas.cpu().numpy()
    abar = diffusion.alphas_cumprod.cpu().numpy()

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.5, 3.4))
    ax1.plot(t, betas, color=SERIES["train"])
    ax1.set_title(r"variance schedule $\beta_t$ (linear)", fontsize=11, color=INK, pad=8)
    ax1.set_xlabel("t", fontsize=10)

    ax2.plot(t, abar, color=SERIES["train"], label=r"$\bar{\alpha}_t$ (signal)")
    ax2.plot(t, np.sqrt(1 - abar), color=SERIES["val"], label=r"$\sqrt{1-\bar{\alpha}_t}$ (noise)")
    ax2.annotate(rf"$\bar{{\alpha}}_T$ = {abar[-1]:.3f}", (t[-1], abar[-1]),
                 textcoords="offset points", xytext=(-8, 10), fontsize=9, color=INK, ha="right")
    ax2.set_title("cumulative signal vs noise", fontsize=11, color=INK, pad=8)
    ax2.set_xlabel("t", fontsize=10)
    ax2.legend(fontsize=9, loc="center right")

    fig.tight_layout()
    return _save(fig, "noise_schedule", save)


@torch.no_grad()
def plot_forward_process(
    vae, diffusion, std: float, n: int = 4, steps: int = 8, save: bool = True
) -> plt.Figure:
    """Decode q(z_t | z_0) at increasing t: real digits dissolving in latent space."""
    use_style()
    x, labels = fixed_val_batch(n)
    x = x.to(CFG.device)
    mu, _ = vae.encode(x)
    z0 = mu / std

    ts = np.linspace(0, diffusion.timesteps - 1, steps).round().astype(int)
    fig, axes = plt.subplots(n, steps, figsize=(0.95 * steps, 1.0 * n))
    for c, ti in enumerate(ts):
        t = torch.full((n,), int(ti), device=CFG.device, dtype=torch.long)
        imgs = _decode(vae, diffusion.q_sample(z0, t), std)
        for r in range(n):
            axes[r, c].imshow(_img(imgs[r]), cmap="gray", vmin=0, vmax=1)
            _blank(axes[r, c])
        axes[0, c].set_title(f"t={ti}", fontsize=9, color=INK_MUTED, pad=4)
    for r in range(n):
        axes[r, 0].set_ylabel(str(int(labels[r])), fontsize=11, color=INK,
                              rotation=0, labelpad=12, va="center")

    fig.suptitle("Forward process: latents noised with $q(z_t \\mid z_0)$, then decoded",
                 fontsize=12, color=INK, y=1.03)
    fig.tight_layout()
    return _save(fig, "forward_process", save)


# --------------------------------------------------------------------------- #
# 5. Training curves
# --------------------------------------------------------------------------- #
def plot_loss_curves(save: bool = True) -> plt.Figure:
    """Three panels: VAE reconstruction, VAE KL, and the diffusion objective.

    Kept on separate axes rather than one dual-axis plot, since the three
    quantities have unrelated scales.
    """
    use_style()
    vae_hist, ldm_hist = load_history("vae"), load_history("ldm")

    panels = [
        ("VAE reconstruction (MSE)", "epoch", {
            "train": vae_hist["train_recon"], "val": vae_hist["val_recon"]}),
        ("VAE KL divergence", "epoch", {
            "train": vae_hist["train_kl"], "val": vae_hist["val_kl"]}),
        (r"Diffusion $L_{simple}$", "epoch", {
            "train": ldm_hist["train_loss"], "val": ldm_hist["val_loss"]}),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(13, 3.6))
    for ax, (title, xlabel, series) in zip(axes, panels):
        # Stagger the two end labels vertically so they never collide when the
        # train and val curves finish close together.
        offsets = {"train": (6, 6, "bottom"), "val": (6, -6, "top")}
        for name, values in series.items():
            epochs = np.arange(1, len(values) + 1)
            ax.plot(epochs, values, color=SERIES[name], label=name)
            # Direct-label the final point instead of annotating every marker.
            dx, dy, va = offsets[name]
            ax.annotate(f"{values[-1]:.3g}", (epochs[-1], values[-1]),
                        textcoords="offset points", xytext=(dx, dy),
                        fontsize=9, color=INK, va=va)
        ax.set_title(title, fontsize=11, color=INK, pad=8)
        ax.set_xlabel(xlabel, fontsize=10)
        ax.margins(x=0.14)
        ax.xaxis.set_major_locator(mpl.ticker.MaxNLocator(integer=True))
        ax.legend(fontsize=9, loc="best")
    fig.tight_layout()
    return _save(fig, "loss_curves", save)


# --------------------------------------------------------------------------- #
# 6. Bonus: bottleneck cross-attention map
# --------------------------------------------------------------------------- #
@torch.no_grad()
def plot_attention_map(
    model, diffusion, vae, std: float,
    digit: int = 7, guidance_scale: float = None, capture_at: int = 0,
    seed: int = 0, save: bool = True,
) -> plt.Figure:
    """The 2x2 bottleneck grid (4 query positions) attending over the L condition tokens."""
    use_style()
    guidance_scale = CFG.sampling.guidance_scale if guidance_scale is None else guidance_scale

    labels = torch.tensor([digit], device=CFG.device)
    z, _, maps = diffusion.sample(model, labels, guidance_scale=guidance_scale,
                                  generator=seeded_generator(seed, CFG.device),
                                  capture_attn_at=capture_at)
    image = _decode(vae, z, std)[0]
    attn = maps["bottleneck"][0].cpu().numpy()          # (N=4, L)
    n_pos, n_tok = attn.shape

    fig, (ax_img, ax) = plt.subplots(
        1, 2, figsize=(2.6 + 0.62 * n_tok, 3.1), gridspec_kw={"width_ratios": [1, 2.4]}
    )
    ax_img.imshow(_img(image), cmap="gray", vmin=0, vmax=1)
    ax_img.set_title(f"sample (class {digit})", fontsize=10, color=INK, pad=6)
    _blank(ax_img)

    im = ax.imshow(attn, cmap=SEQUENTIAL, vmin=0, aspect="auto")
    ax.set_xticks(range(n_tok), [f"$\\tau_{{{i}}}$" for i in range(n_tok)])
    ax.set_yticks(range(n_pos), [f"({i // 2},{i % 2})" for i in range(n_pos)])
    ax.set_xlabel("condition tokens", fontsize=10)
    ax.set_ylabel("2x2 spatial position", fontsize=10)
    ax.set_title(f"bottleneck cross-attention at t={capture_at}", fontsize=10, color=INK, pad=6)
    ax.grid(False)

    # Values on cells; ink flips to white on the dark end of the ramp.
    hi = attn.max()
    for i in range(n_pos):
        for j in range(n_tok):
            ax.text(j, i, f"{attn[i, j]:.2f}", ha="center", va="center", fontsize=8,
                    color="#ffffff" if attn[i, j] > 0.72 * hi else INK)

    cbar = fig.colorbar(im, ax=ax, fraction=0.045, pad=0.03)
    cbar.set_label("attention weight", fontsize=9, color=INK)
    cbar.outline.set_visible(False)
    fig.tight_layout()
    return _save(fig, "attention_map", save)


# --------------------------------------------------------------------------- #
def render_all(model, diffusion, vae, std: float, save: bool = True) -> Dict[str, plt.Figure]:
    """Render every report figure in one call."""
    return {
        "vae_reconstructions": plot_vae_reconstructions(vae, save=save),
        "conditional_grid": plot_conditional_grid(model, diffusion, vae, std, save=save),
        "cfg_sweep": plot_cfg_sweep(model, diffusion, vae, std, save=save),
        "denoising_trajectory": plot_denoising_trajectory(model, diffusion, vae, std, save=save),
        "loss_curves": plot_loss_curves(save=save),
        "attention_map": plot_attention_map(model, diffusion, vae, std, save=save),
    }
