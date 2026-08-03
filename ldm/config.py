"""Central hyperparameters, paths and device selection.

Every tunable value used anywhere in the project lives here so that a run is
fully described by this single file.
"""

from dataclasses import dataclass, field
from pathlib import Path

import torch

# --------------------------------------------------------------------------- #
# Paths
# --------------------------------------------------------------------------- #
ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
CKPT_DIR = ROOT / "checkpoints"
OUTPUT_DIR = ROOT / "outputs"
FIGURE_DIR = OUTPUT_DIR / "figures"
HISTORY_DIR = OUTPUT_DIR / "history"

VAE_CKPT = CKPT_DIR / "vae.pt"
UNET_CKPT = CKPT_DIR / "unet.pt"
LATENT_STATS = CKPT_DIR / "latent_stats.pt"

for _d in (DATA_DIR, CKPT_DIR, OUTPUT_DIR, FIGURE_DIR, HISTORY_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# --------------------------------------------------------------------------- #
# Global
# --------------------------------------------------------------------------- #
SEED = 1234
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

IMAGE_SIZE = 32          # MNIST padded from 28x28
IMAGE_CHANNELS = 1
NUM_CLASSES = 10
NULL_CLASS = NUM_CLASSES  # index 10 == the null token used by CFG


@dataclass
class VAEConfig:
    """Phase 1: convolutional VAE compressing 1x32x32 -> 4x4x4."""

    in_channels: int = IMAGE_CHANNELS
    latent_channels: int = 4
    latent_size: int = 4                       # spatial extent -> (4, 4, 4)
    hidden_channels: tuple = (32, 64, 128)     # one stride-2 stage per entry

    beta: float = 0.05                         # final KL weight
    kl_warmup_epochs: int = 5                  # linear ramp 0 -> beta

    epochs: int = 20
    batch_size: int = 128
    lr: float = 1e-3
    grad_clip: float = 1.0


@dataclass
class CondConfig:
    """Phase 3: conditioning encoder tau_theta."""

    num_embeddings: int = NUM_CLASSES + 1   # 11 identifiers (10 digits + null)
    embed_dim: int = 32                     # label embedding width
    num_tokens: int = 8                     # L
    token_dim: int = 64                     # d_tau


@dataclass
class UNetConfig:
    """Phase 3: tiny U-Net operating on the 4x4x4 latent."""

    in_channels: int = 4
    base_channels: int = 32       # encoder / decoder width
    mid_channels: int = 64        # bottleneck width
    time_embed_dim: int = 128
    sinusoidal_dim: int = 32
    attn_dim: int = 64            # inner dim of Q/K/V projections


@dataclass
class DiffusionConfig:
    """Phase 4: DDPM forward process and CFG."""

    timesteps: int = 200          # T
    beta_start: float = 1e-4
    beta_end: float = 0.02
    p_drop: float = 0.1           # CFG null-conditioning probability
    posterior_sigma: str = "beta_tilde"   # "beta_tilde" or "beta"

    epochs: int = 60
    batch_size: int = 128
    lr: float = 1e-3
    grad_clip: float = 1.0
    ema_decay: float = 0.999


@dataclass
class SamplingConfig:
    """Phase 5: inference defaults."""

    guidance_scale: float = 3.0
    cfg_sweep: tuple = (0.0, 1.0, 3.0, 5.0, 10.0)
    trajectory_frames: int = 15   # evenly spaced snapshots for the report


@dataclass
class Config:
    vae: VAEConfig = field(default_factory=VAEConfig)
    cond: CondConfig = field(default_factory=CondConfig)
    unet: UNetConfig = field(default_factory=UNetConfig)
    diffusion: DiffusionConfig = field(default_factory=DiffusionConfig)
    sampling: SamplingConfig = field(default_factory=SamplingConfig)

    seed: int = SEED
    device: torch.device = DEVICE
    # 0 is required on Windows notebooks; raise to 2-4 on Linux (e.g. Kaggle),
    # where dataloading is otherwise the bottleneck for these small models.
    num_workers: int = 0
    # Split each batch over all visible GPUs. Off by default: these models are
    # small enough that the scatter/gather overhead usually outweighs the gain.
    # If enabled, raise the batch sizes so each GPU still gets a useful slice.
    multi_gpu: bool = False

    @property
    def latent_shape(self) -> tuple:
        return (self.vae.latent_channels, self.vae.latent_size, self.vae.latent_size)


CFG = Config()
