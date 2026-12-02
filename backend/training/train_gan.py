"""
Training loop for the class-specific GAN refiner (ablations B/C) and the
GAN-only generator (ablation A).

    L_G = λ_adv · L_adv + λ_perc · L_texture(VGG Gram) + λ_content · L1(refined, input)
    L_D = LSGAN (real train-patient images vs refined images)

For refinement, a pool of diffusion samples is generated once with the trained
(EMA) diffusion model and reused, instead of re-running DDIM for every batch.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Callable, Iterable, Optional

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torch.amp import GradScaler, autocast

from backend.models.diffusion import DDPM
from backend.models.gan import RefinementGAN
from backend.utils.logging_utils import ExperimentLogger


@torch.no_grad()
def build_diffusion_pool(
    diffusion_model: DDPM, conditioning_layer: Optional[nn.Module], class_label: int,
    count: int, latent_dim: int, device: torch.device, ddim_steps: int = 25,
    guidance_scale: float = 1.5, batch_size: int = 64,
    progress: Optional[Callable[[int, int], None]] = None,
) -> torch.Tensor:
    """Sample ``count`` diffusion images of one class (kept on ``device``)."""
    diffusion_model = diffusion_model.to(device).eval()
    pool = []
    done = 0
    while done < count:
        n = min(batch_size, count - done)
        cond = None
        if conditioning_layer is not None:
            cdev = next(conditioning_layer.parameters()).device
            z = torch.randn(n, latent_dim, device=cdev)
            cond = conditioning_layer(z, torch.full((n,), class_label, device=cdev)).to(device)
        pool.append(diffusion_model.sample(n, cond, "ddim", ddim_steps, device, guidance_scale=guidance_scale))
        done += n
        if progress:
            progress(done, count)
    return torch.cat(pool)


def train_gan(
    gan: RefinementGAN,
    real_batches: Iterable,
    diffusion_model: Optional[DDPM],
    conditioning_layer: Optional[nn.Module] = None,
    latent_dim: int = 64,
    epochs: int = 20,
    gradient_accumulation_steps: int = 1,
    mixed_precision: bool = True,
    checkpoint_dir: str = "checkpoints/gan",
    save_every: int = 5,
    device: torch.device = torch.device("cpu"),
    logger: Optional[ExperimentLogger] = None,
    progress_callback: Optional[Callable] = None,
    input_mode: str = "diffusion",
    learning_rate: float = 0.0002,
    beta1: float = 0.5,
    beta2: float = 0.999,
    ddim_steps: int = 25,
    batch_callback: Optional[Callable] = None,
    class_label: int = 0,
    pool_size: int = 1024,
    guidance_scale: float = 1.5,
    pool_progress: Optional[Callable[[int, int], None]] = None,
    sample_path: Optional[str] = None,
) -> dict:
    """Train the refiner / generator. ``real_batches`` yields ([-1,1] images on device, labels)."""
    checkpoint_dir = Path(checkpoint_dir)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    if input_mode not in {"diffusion", "noise"}:
        raise ValueError("input_mode must be 'diffusion' or 'noise'")
    if input_mode == "diffusion" and diffusion_model is None:
        raise ValueError("diffusion_model is required for diffusion refiner training")

    gan = gan.to(device).train()
    gan.generator.residual = input_mode == "diffusion"
    pool = None
    if input_mode == "diffusion":
        if conditioning_layer is not None:
            conditioning_layer = conditioning_layer.to("cpu").float().eval()
        pool = build_diffusion_pool(
            diffusion_model, conditioning_layer, class_label, pool_size, latent_dim, device,
            ddim_steps=ddim_steps, guidance_scale=guidance_scale, progress=pool_progress,
        )
        diffusion_model.to("cpu")
        if device.type == "cuda":
            torch.cuda.empty_cache()

    opt_g = torch.optim.Adam(gan.generator.parameters(), lr=learning_rate, betas=(beta1, beta2))
    opt_d = torch.optim.Adam(gan.discriminator.parameters(), lr=learning_rate, betas=(beta1, beta2))
    use_amp = mixed_precision and device.type == "cuda"
    scaler_g = GradScaler("cuda", enabled=use_amp)
    scaler_d = GradScaler("cuda", enabled=use_amp)
    history = {"g_losses": [], "d_losses": [], "adv_losses": [], "perc_losses": [], "content_losses": []}
    fixed_inputs = None

    for epoch in range(epochs):
        started = time.time()
        sums = {"g": 0.0, "d": 0.0, "adv": 0.0, "perc": 0.0, "content": 0.0}
        num_batches = 0
        for step, (real_images, _labels) in enumerate(real_batches):
            batch_size = real_images.shape[0]
            if pool is not None:
                inputs = pool[torch.randint(0, len(pool), (batch_size,), device=pool.device)]
            else:
                inputs = torch.randn_like(real_images)
            if fixed_inputs is None:
                fixed_inputs = inputs[:8].detach().clone()

            with autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                d_losses = gan.compute_discriminator_loss(real_images, inputs)
            opt_d.zero_grad(set_to_none=True)
            scaler_d.scale(d_losses["total"]).backward()
            scaler_d.step(opt_d)
            scaler_d.update()

            with autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                g_losses = gan.compute_generator_loss(inputs, real_images)
            opt_g.zero_grad(set_to_none=True)
            scaler_g.scale(g_losses["total"]).backward()
            scaler_g.step(opt_g)
            scaler_g.update()

            sums["g"] += g_losses["total"].item()
            sums["d"] += d_losses["total"].item()
            sums["adv"] += g_losses["adversarial"]
            sums["perc"] += g_losses["perceptual"]
            sums["content"] += g_losses["content"]
            num_batches += 1
            if batch_callback:
                batch_callback(epoch, step + 1, len(real_batches), sums["g"] / num_batches)

        n = max(num_batches, 1)
        if not (np.isfinite(sums["g"]) and np.isfinite(sums["d"])):
            raise RuntimeError(
                f"GAN losses became non-finite in epoch {epoch + 1} (G={sums['g'] / n}, D={sums['d'] / n}); "
                "refusing to save a broken refiner."
            )
        history["g_losses"].append(sums["g"] / n)
        history["d_losses"].append(sums["d"] / n)
        history["adv_losses"].append(sums["adv"] / n)
        history["perc_losses"].append(sums["perc"] / n)
        history["content_losses"].append(sums["content"] / n)
        state = {
            "generator_state_dict": gan.generator.state_dict(),
            "discriminator_state_dict": gan.discriminator.state_dict(),
            "epoch": epoch,
            "input_mode": input_mode,
            "class_label": class_label,
            "history": history,
        }
        torch.save(state, checkpoint_dir / "latest.pt")
        if (epoch + 1) % save_every == 0:
            torch.save(state, checkpoint_dir / f"epoch_{epoch + 1}.pt")
        if logger:
            logger.log_metrics({"gan_g_loss": sums["g"] / n, "gan_d_loss": sums["d"] / n,
                                "gan_adv_loss": sums["adv"] / n, "gan_texture_loss": sums["perc"] / n,
                                "gan_content_loss": sums["content"] / n}, step=epoch)
            logger.logger.info(f"GAN epoch {epoch + 1}/{epochs} G={sums['g'] / n:.4f} "
                               f"D={sums['d'] / n:.4f} time={time.time() - started:.1f}s")
        if progress_callback:
            progress_callback(epoch + 1, epochs, sums["g"] / n)

    if sample_path and fixed_inputs is not None:
        gan.eval()
        with torch.no_grad():
            refined = gan(fixed_inputs)
        rows = [fixed_inputs, refined] if input_mode == "diffusion" else [refined]
        grid = np.concatenate([
            np.concatenate(list(((r + 1) * 127.5).round().clamp(0, 255).byte().permute(0, 2, 3, 1).cpu().numpy()), axis=1)
            for r in rows
        ], axis=0)
        Path(sample_path).parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(grid).resize((grid.shape[1] * 2, grid.shape[0] * 2), Image.NEAREST).save(sample_path)
    return history
