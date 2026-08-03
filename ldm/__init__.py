"""Lightweight class-conditional Latent Diffusion Model for MNIST.

Submodules are imported explicitly (e.g. ``from ldm.vae import VAE``) so that
loading the package does not pull in torch-heavy modules that a caller does not
need.
"""

__version__ = "1.0.0"
