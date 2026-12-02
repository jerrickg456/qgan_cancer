"""Shared GAN refiner / GAN-only training entry point (used by CLI and API)."""

from __future__ import annotations

from pathlib import Path
from typing import Callable, Optional

from backend.data.dataset_manager import assert_train_only, load_manifest
from backend.data.tensor_cache import TensorBatches, build_tensor_cache
from backend.models.factory import (
    build_conditioner, build_diffusion, build_gan, load_diffusion_checkpoint, preferred_checkpoint,
)
from backend.training.train_gan import train_gan
from backend.utils.logging_utils import ExperimentLogger
from backend.utils.seed import set_seed

CLASS_NAMES = ("benign", "malignant")


def run_gan_training(
    config,
    mode: str,
    class_name: str,
    epochs: int,
    learning_rate: Optional[float] = None,
    progress_callback: Optional[Callable] = None,
    batch_callback: Optional[Callable] = None,
    pool_progress: Optional[Callable] = None,
    message: Optional[Callable[[str], None]] = None,
) -> dict:
    """Train the ``mode`` ("quantum" | "classical" | "gan_only") GAN for one class."""
    set_seed(config.random_seed)
    say = message or (lambda text: print(text, flush=True))
    label = CLASS_NAMES.index(class_name)
    records = load_manifest(config.manifest_path, "train")
    assert_train_only(records)
    images, labels = build_tensor_cache(records, config.image_size, Path(config.manifest_path).parent)
    keep = labels == label
    batches = TensorBatches(images[keep], labels[keep], config.gan_batch_size, config.device)

    diffusion = conditioner = None
    input_mode = "noise" if mode == "gan_only" else "diffusion"
    if input_mode == "diffusion":
        path = preferred_checkpoint(Path(config.checkpoint_dir) / "diffusion" / mode)
        if not path.is_file():
            raise FileNotFoundError(f"Train the {mode} diffusion model before its GAN refiner ({path} missing).")
        diffusion = build_diffusion(config)
        conditioner = build_conditioner(config, mode)
        load_diffusion_checkpoint(diffusion, conditioner, path, "cpu")
        say(f"Sampling a pool of {min(1024, int(keep.sum()))} {class_name} diffusion images from {path.name}")

    logger = ExperimentLogger(config.log_dir, f"gan_{mode}_{class_name}")
    logger.log_config(config.to_dict() | {"gan_mode": mode, "class_name": class_name})
    try:
        history = train_gan(
            gan=build_gan(config), real_batches=batches, diffusion_model=diffusion,
            conditioning_layer=conditioner, latent_dim=config.latent_dim, epochs=epochs,
            mixed_precision=config.mixed_precision,
            checkpoint_dir=str(Path(config.checkpoint_dir) / "gan" / mode / class_name),
            save_every=config.save_every_epochs, device=config.device, logger=logger,
            progress_callback=progress_callback, input_mode=input_mode,
            learning_rate=learning_rate or config.gan_lr, beta1=config.gan_beta1, beta2=config.gan_beta2,
            ddim_steps=25, batch_callback=batch_callback, class_label=label,
            pool_size=min(1024, int(keep.sum())), guidance_scale=config.guidance_scale,
            pool_progress=pool_progress,
            sample_path=str(Path(config.results_dir) / "samples" / f"gan_{mode}_{class_name}.png"),
        )
    except BaseException as error:
        logger.finish("cancelled" if error.__class__.__name__ == "JobCancelled" else "failed")
        raise
    logger.finish("completed")
    return history
