# Class-Conditional Latent Diffusion on MNIST

A lightweight Latent Diffusion Model built from scratch in PyTorch: a convolutional VAE
compresses MNIST into a `4 x 4 x 4` latent space, and a tiny cross-attention U-Net learns
to denoise in that space, conditioned on the digit label via classifier-free guidance.

Implements the ideas of *High-Resolution Image Synthesis with Latent Diffusion Models*
(Rombach et al., 2022), *Denoising Diffusion Probabilistic Models* (Ho et al., 2020) and
*Classifier-Free Diffusion Guidance* (Ho & Salimans, 2022).

```
x (1x32x32) --E--> z (4x4x4) --/sigma--> z_hat --DDPM(t, c)--> z_hat --*sigma--> z --D--> x_hat
                                                    ^
                                                    |  cross-attention
                                    tau_theta(label) -> (L, d_tau) tokens
```

## Layout

```
ldm_mnist/
├── LDM_MNIST.ipynb        # outline notebook: imports the package, runs everything
├── ldm/
│   ├── config.py          # every hyperparameter, path and seed
│   ├── utils.py           # seeding, EMA, history I/O
│   ├── data.py            # MNIST padded 28x28 -> 32x32
│   ├── vae.py             # phase 1: encoder / decoder / ELBO
│   ├── train_vae.py       # phase 1: training loop with KL warm-up
│   ├── latent_utils.py    # phase 2: latent extraction and global sigma
│   ├── conditioning.py    # phase 3: tau_theta, null token, CFG dropout
│   ├── attention.py       # phase 3: single-head cross-attention (from scratch)
│   ├── unet.py            # phase 3: tiny U-Net + sinusoidal time embedding
│   ├── diffusion.py       # phases 4/5: schedule, L_simple, CFG sampler
│   ├── train_ldm.py       # phase 4: diffusion training loop
│   └── visualize.py       # every report figure
├── checkpoints/           # vae.pt, unet.pt, latent_stats.pt (tracked)
└── outputs/
    ├── figures/           # rendered PNGs
    └── history/           # raw loss curves as JSON
```

## Setup

```bash
pip install -r requirements.txt
```

MNIST downloads automatically on first use into `data/` (gitignored).

## Training

**Order matters.** Sigma is a property of the trained VAE, and the diffusion model is
trained on latents scaled by that sigma:

```bash
python -m ldm.train_vae         # phase 1 -> checkpoints/vae.pt
python -m ldm.latent_utils      # phase 2 -> checkpoints/latent_stats.pt
python -m ldm.train_ldm         # phase 4 -> checkpoints/unet.pt
```

Re-run `ldm.latent_utils` after **any** VAE retrain. The U-Net checkpoint records the
sigma it was trained with, and the notebook asserts it still matches the stats file, so a
stale sigma fails loudly rather than silently degrading samples.

Both scripts accept `--epochs N` and `--quiet` (disables per-batch progress bars).

Defaults: VAE 20 epochs, diffusion 60 epochs, batch size 128, Adam at 1e-3.

### Multi-GPU training

Training can be split across all visible GPUs. It is **off by default**:

```python
from ldm.config import CFG

CFG.multi_gpu = True             # split each batch over all visible GPUs
CFG.vae.batch_size = 256         # scale up so each GPU still gets a useful slice
CFG.diffusion.batch_size = 256
```

This uses `nn.DataParallel`, which keeps everything in a single process and therefore
works unchanged inside a notebook. It is safe here specifically because the models
contain no BatchNorm — GroupNorm and LayerNorm compute per-replica statistics that need
no synchronisation.

Checkpoints are always written unwrapped, so a run started on several GPUs is loadable on
one and vice versa. The frozen VAE encoder used during diffusion training stays on the
primary device: it is called through `encode()` rather than `forward()`, which
`DataParallel` does not intercept.

Worth measuring before relying on it: with a 405k-parameter U-Net operating on `4x4`
latents, per-step compute is small enough that scatter/gather overhead can exceed the
speedup. Dataloading is usually the real bottleneck, so `CFG.num_workers = 2` (or more,
on platforms that support worker processes) is often the larger win.

## Sampling

```python
import torch
from ldm.config import CFG
from ldm.latent_utils import load_latent_stats, unscale_latents
from ldm.train_ldm import load_ldm
from ldm.train_vae import load_vae
from ldm.utils import seeded_generator

vae = load_vae()
model, diffusion, _ = load_ldm()          # EMA weights
std = load_latent_stats()["std"]

labels = torch.arange(10, device=CFG.device)          # one of each digit
z = diffusion.sample(model, labels, guidance_scale=3.0,
                     generator=seeded_generator(1234, CFG.device))
images = vae.decode(unscale_latents(z, std))          # (10, 1, 32, 32) in [0, 1]
```

Regenerate every figure at once:

```python
from ldm.visualize import render_all
render_all(model, diffusion, vae, std)     # writes outputs/figures/*.png
```

## Notebook

`LDM_MNIST.ipynb` walks through all five phases, importing from `ldm/` rather than
redefining anything. **The whole project can be trained and run from the notebook alone**
— the command-line entry points above are an equivalent convenience, not a prerequisite.

In the setup cell:

```python
RETRAIN_VAE = True      # phase 1, then sigma is recomputed automatically
RETRAIN_LDM = True      # phase 4
VAE_EPOCHS  = None      # None uses the config default (20)
LDM_EPOCHS  = None      # None uses the config default (60)
```

Then *Restart & Run All*. With both flags `True` the notebook trains the VAE, recomputes
sigma from the newly trained encoder, trains the diffusion U-Net, writes all three
checkpoints, and renders every figure — in that order, in one pass. Leaving them `False`
(the default) loads the committed checkpoints instead, so the notebook runs end to end in
a couple of minutes.

## Reproducibility

`CFG.seed = 1234` seeds Python, NumPy and torch in every entry point. Sampling takes an
explicit `torch.Generator`, so figures are reproducible independently of global RNG
state. Training uses `cudnn.deterministic = True`.

## Hyperparameters

| | value | where |
|---|---|---|
| Latent shape | `(4, 4, 4)`, downsampling f = 8 | `VAEConfig` |
| KL weight beta | 0.05, linear warm-up over 5 epochs | `VAEConfig` |
| Condition tokens | L = 8, d_tau = 64, embed dim 32 | `CondConfig` |
| Condition ids | 11 (digits 0-9 + null at index 10) | `config.NULL_CLASS` |
| U-Net widths | 4 -> 32 -> 64 -> 32 -> 4 | `UNetConfig` |
| Timesteps | T = 200, linear beta 1e-4 -> 0.02 | `DiffusionConfig` |
| CFG dropout | p_drop = 0.1 | `DiffusionConfig` |
| Guidance scale | 3.0 default; sweep {0, 1, 3, 5, 10} | `SamplingConfig` |

Model sizes: VAE 360k parameters, U-Net 405k (including 17k for tau_theta).

## Implementation notes

**Cross-attention is written by hand.** `ldm/attention.py` uses three `nn.Linear`
projections, `torch.bmm` and `torch.softmax`. `nn.MultiheadAttention` is not used
anywhere. Single head, as permitted. `SpatialCrossAttention` flattens a `(B, C, H, W)`
map into `N = H*W` queries; passing `return_attn=True` returns the `(B, N, L)` matrix
used for the attention figure.

**Zero-initialised residual branches.** `ResBlock.conv2`, the final output conv and both
attention output projections start at zero (the ADM/LDM convention), so the network is an
exact identity at initialisation. Gradient consequently reaches the interior only after
2-3 optimiser steps; this is expected, not a dead path.

**On `alpha_bar_T`.** With T = 200 and beta running to 0.02 the forward process leaves
`alpha_bar_T = 0.132`, so `z_T` still retains about 36% of `z_0` while sampling begins
from pure noise. These are the values the project specifies (DDPM's `beta_end = 0.02`
assumes T = 1000, where `alpha_bar_T ~ 4e-5`). If samples look washed out, raising
`CFG.diffusion.beta_end` to ~0.05 closes the gap.

**Latent-space trajectories.** Early frames of the denoising figure are smooth blobs
rather than pixel static: `z_T` is white noise *in latent space*, and the decoder maps any
latent to a plausible image. This is a direct illustration of the VAE discarding
imperceptible high-frequency detail.

## Deliverables

| Requirement | Location |
|---|---|
| Codebase | `ldm/` + `LDM_MNIST.ipynb` |
| Pre-trained weights | `checkpoints/vae.pt`, `checkpoints/unet.pt` |
| VAE reconstructions | `outputs/figures/vae_reconstructions.png` |
| Conditional generation grid | `outputs/figures/conditional_grid.png` |
| CFG analysis | `outputs/figures/cfg_sweep.png` |
| Denoising trajectory | `outputs/figures/denoising_trajectory.png` |
| Training log | `outputs/figures/loss_curves.png`, `outputs/history/*.json` |
| Attention map (bonus) | `outputs/figures/attention_map.png` |
