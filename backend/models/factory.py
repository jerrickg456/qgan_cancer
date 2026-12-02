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
            simulator=getattr(config, "quantum_simulator", "torch"),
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
        prediction_type=config.prediction_type,
        cond_drop_prob=config.cond_drop_prob,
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
    """Select the generation checkpoint: latest.pt (EMA weights), else best.pt."""
    directory = Path(directory)
    latest = directory / "latest.pt"
    if latest.is_file():
        return latest
    best = directory / "best.pt"
    return best if best.is_file() else latest


def load_diffusion_checkpoint(
    model: DDPM, conditioner, path: str | Path, device: torch.device, prefer_ema: bool = True
) -> dict:
    """Load diffusion + conditioner weights, preferring the EMA copies when present.

    The checkpoint also records how the model was trained (prediction type and
    noise schedule); the schedule buffers are part of the state dict, and the
    prediction type is restored here so sampling always matches training.
    """
    path = require_checkpoint(path)
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    use_ema = prefer_ema and "ema_state_dict" in checkpoint
    model.load_state_dict(
        checkpoint["ema_state_dict" if use_ema else "model_state_dict"], strict=True
    )
    model.prediction_type = checkpoint.get("diffusion_config", {}).get("prediction_type", "eps")
    if conditioner is not None:
        key = "ema_conditioning_state_dict" if use_ema and "ema_conditioning_state_dict" in checkpoint             else "conditioning_state_dict"
        if key not in checkpoint:
            raise KeyError(f"Checkpoint has no conditioning weights: {path}")
        conditioner.load_state_dict(checkpoint[key], strict=True)
    checkpoint["loaded_ema"] = use_ema
    return checkpoint


def load_gan_checkpoint(model: RefinementGAN, path: str | Path, device: torch.device) -> dict:
    path = require_checkpoint(path)
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    model.generator.load_state_dict(checkpoint["generator_state_dict"], strict=True)
    model.generator.residual = checkpoint.get("input_mode", "diffusion") != "noise"
    if "discriminator_state_dict" in checkpoint:
        model.discriminator.load_state_dict(checkpoint["discriminator_state_dict"], strict=True)
    return checkpoint
