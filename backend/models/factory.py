"""Config-driven model construction and strict checkpoint loading."""

from __future__ import annotations

from pathlib import Path

import torch

from backend.models.diffusion import DDPM
from backend.models.gan import RefinementGAN
from backend.models.quantum_layer import ClassicalFeatureLayer, QuantumFeatureLayer


def build_conditioner(config, mode: str):
    common = {
        "latent_dim": config.latent_dim,
        "class_emb_dim": config.class_embedding_dim,
        "num_classes": config.num_classes,
        "num_qubits": config.num_qubits,
        "num_layers": config.quantum_layers,
        "conditioning_dim": config.conditioning_dim,
    }
    if mode == "quantum":
        return QuantumFeatureLayer(
            **common,
            backend=config.quantum_backend,
            diff_method=config.quantum_diff_method,
        )
    if mode == "classical":
        return ClassicalFeatureLayer(**common)
    raise ValueError("conditioning mode must be 'classical' or 'quantum'")


def build_diffusion(config) -> DDPM:
    return DDPM(
        image_size=config.image_size,
        channels=config.unet_channels,
        conditioning_dim=config.conditioning_dim,
        num_timesteps=config.diffusion_timesteps,
        beta_start=config.beta_start,
        beta_end=config.beta_end,
        beta_schedule=config.beta_schedule,
        use_gradient_checkpointing=config.gradient_checkpointing,
        device=torch.device("cpu"),
    )


def build_gan(config) -> RefinementGAN:
    return RefinementGAN(
        num_residual_blocks=config.gan_num_residual_blocks,
        loss_type=config.gan_loss_type,
        lambda_adv=config.gan_lambda_adv,
        lambda_perc=config.gan_lambda_perc,
        lambda_content=config.gan_lambda_content,
    )


def require_checkpoint(path: str | Path) -> Path:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Required trained checkpoint not found: {path}")
    return path


def preferred_checkpoint(directory: str | Path) -> Path:
    """Select the best validation/training checkpoint, falling back to latest."""
    directory = Path(directory)
    best = directory / "best.pt"
    return best if best.is_file() else directory / "latest.pt"


def load_diffusion_checkpoint(
    model: DDPM, conditioner, path: str | Path, device: torch.device
) -> dict:
    path = require_checkpoint(path)
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    if conditioner is not None:
        if "conditioning_state_dict" not in checkpoint:
            raise KeyError(f"Checkpoint has no conditioning weights: {path}")
        conditioner.load_state_dict(checkpoint["conditioning_state_dict"], strict=True)
    return checkpoint


def load_gan_checkpoint(model: RefinementGAN, path: str | Path, device: torch.device) -> dict:
    path = require_checkpoint(path)
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    model.generator.load_state_dict(checkpoint["generator_state_dict"], strict=True)
    if "discriminator_state_dict" in checkpoint:
        model.discriminator.load_state_dict(checkpoint["discriminator_state_dict"], strict=True)
    return checkpoint
