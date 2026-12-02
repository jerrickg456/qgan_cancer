"""
Training loop for the class-conditional DDPM.

- Quantum (PQC) or classical conditioning, trained jointly with the UNet
- In-memory GPU batches (see backend/data/tensor_cache.py)
- Mixed precision, linear warm-up + cosine learning-rate decay
- Exponential moving average (EMA) of UNet *and* conditioner weights; the EMA
  copy is what generation uses
- Classifier-free-guidance training via conditioning dropout (DDPM.cond_drop_prob)
- Resumable checkpoints and periodic sample grids for visual monitoring
"""

from __future__ import annotations

import copy
import math
import time
from pathlib import Path
from typing import Callable, Iterable, Optional

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torch.amp import GradScaler, autocast

from backend.models.diffusion import DDPM
from backend.utils.logging_utils import ExperimentLogger


@torch.no_grad()
def _ema_update(ema: nn.Module, model: nn.Module, decay: float) -> None:
    for ema_p, p in zip(ema.parameters(), model.parameters()):
        ema_p.lerp_(p.detach().to(ema_p.device), 1.0 - decay)
    for ema_b, b in zip(ema.buffers(), model.buffers()):
        ema_b.copy_(b.to(ema_b.device))


@torch.no_grad()
def save_sample_grid(
    ddpm: DDPM, conditioner: Optional[nn.Module], latent_dim: int, path: Path,
    device: torch.device, per_class: int = 8, guidance_scale: float = 1.5, ddim_steps: int = 50,
    seed: int = 1234,
) -> Path:
    """Write a 2-row grid (benign / malignant) of DDIM samples."""
    ddpm.eval()
    generator = torch.Generator().manual_seed(seed)
    rows = []
    for label in (0, 1):
        cond = None
        if conditioner is not None:
            cdev = next(conditioner.parameters()).device
            z = torch.randn(per_class, latent_dim, generator=generator).to(cdev)
            cond = conditioner(z, torch.full((per_class,), label, device=cdev)).to(device)
        torch.manual_seed(seed + label)
        x = ddpm.sample(per_class, cond, "ddim", ddim_steps, device, guidance_scale=guidance_scale)
        x = ((x + 1) * 127.5).round().clamp(0, 255).byte().permute(0, 2, 3, 1).cpu().numpy()
        rows.append(np.concatenate(list(x), axis=1))
    grid = np.concatenate(rows, axis=0)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(grid).resize((grid.shape[1] * 2, grid.shape[0] * 2), Image.NEAREST).save(path)
    return path


def train_diffusion(
    ddpm: DDPM,
    train_batches: Iterable,
    conditioning_layer: Optional[nn.Module] = None,
    latent_dim: int = 64,
    epochs: int = 120,
    learning_rate: float = 2e-4,
    gradient_accumulation_steps: int = 1,
    mixed_precision: bool = True,
    checkpoint_dir: str = "checkpoints/diffusion",
    save_every: int = 5,
    device: torch.device = torch.device("cpu"),
    logger: Optional[ExperimentLogger] = None,
    progress_callback: Optional[Callable] = None,
    resume_from: Optional[str] = None,
    batch_callback: Optional[Callable] = None,
    ema_decay: float = 0.999,
    warmup_steps: int = 500,
    sample_dir: Optional[str] = None,
    sample_every: int = 5,
    guidance_scale: float = 1.5,
    diffusion_config: Optional[dict] = None,
) -> dict:
    """Train the DDPM (+ conditioner). ``epochs`` is the *total* epoch target.

    ``train_batches`` yields ``(images in [-1, 1] on device, labels)``.
    ``batch_callback(epoch, step, steps, loss)`` may raise to abort (cancellation).
    """
    checkpoint_dir = Path(checkpoint_dir)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    torch.backends.cudnn.benchmark = True

    ddpm = ddpm.to(device).train()
    cond_device = torch.device("cpu")
    if conditioning_layer is not None:
        conditioning_layer = conditioning_layer.to(cond_device).float().train()

    params = list(ddpm.parameters()) + (
        list(conditioning_layer.parameters()) if conditioning_layer is not None else []
    )
    optimizer = torch.optim.AdamW(params, lr=learning_rate, weight_decay=1e-4)
    steps_per_epoch = max(1, len(train_batches) // gradient_accumulation_steps)
    total_steps = max(1, epochs * steps_per_epoch)

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return (step + 1) / warmup_steps
        progress = min(1.0, (step - warmup_steps) / max(1, total_steps - warmup_steps))
        return 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * progress))

    lr_scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    use_amp = mixed_precision and device.type == "cuda"
    scaler = GradScaler("cuda", enabled=use_amp)

    ema_model = copy.deepcopy(ddpm).eval().requires_grad_(False)
    ema_cond = (
        copy.deepcopy(conditioning_layer).eval().requires_grad_(False)
        if conditioning_layer is not None else None
    )

    history = {"epoch_losses": [], "best_loss": float("inf")}
    start_epoch = 0
    global_step = 0
    if resume_from:
        checkpoint = torch.load(resume_from, map_location="cpu", weights_only=False)
        ddpm.load_state_dict(checkpoint["model_state_dict"])
        if conditioning_layer is not None and "conditioning_state_dict" in checkpoint:
            conditioning_layer.load_state_dict(checkpoint["conditioning_state_dict"])
        if "ema_state_dict" in checkpoint:
            ema_model.load_state_dict(checkpoint["ema_state_dict"])
            if ema_cond is not None and "ema_conditioning_state_dict" in checkpoint:
                ema_cond.load_state_dict(checkpoint["ema_conditioning_state_dict"])
        else:
            ema_model.load_state_dict(ddpm.state_dict())
            if ema_cond is not None:
                ema_cond.load_state_dict(conditioning_layer.state_dict())
        if "optimizer_state_dict" in checkpoint:
            try:
                optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
            except ValueError:
                pass
        start_epoch = int(checkpoint.get("epoch", -1)) + 1
        global_step = int(checkpoint.get("global_step", start_epoch * steps_per_epoch))
        history = checkpoint.get("history", history)
        for _ in range(global_step):
            lr_scheduler.step()

    def save(path: Path, epoch: int, loss: float) -> None:
        state = {
            "model_state_dict": ddpm.state_dict(),
            "ema_state_dict": ema_model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "epoch": epoch,
            "global_step": global_step,
            "loss": loss,
            "history": history,
            "diffusion_config": {
                "prediction_type": ddpm.prediction_type,
                "cond_drop_prob": ddpm.cond_drop_prob,
                "ema_decay": ema_decay,
                **(diffusion_config or {}),
            },
        }
        if conditioning_layer is not None:
            state["conditioning_state_dict"] = conditioning_layer.state_dict()
            state["ema_conditioning_state_dict"] = ema_cond.state_dict()
        tmp = path.with_suffix(".tmp")
        torch.save(state, tmp)
        tmp.replace(path)

    for epoch in range(start_epoch, epochs):
        ddpm.train()
        if conditioning_layer is not None:
            conditioning_layer.train()
        epoch_loss = 0.0
        num_batches = 0
        started = time.time()
        optimizer.zero_grad(set_to_none=True)
        for step, (images, labels) in enumerate(train_batches):
            cond = None
            if conditioning_layer is not None:
                z = torch.randn(images.shape[0], latent_dim, device=cond_device)
                cond = conditioning_layer(z, labels.to(cond_device)).to(device, non_blocking=True)
            with autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                loss = ddpm(images, cond) / gradient_accumulation_steps
            scaler.scale(loss).backward()
            if (step + 1) % gradient_accumulation_steps == 0:
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(params, max_norm=1.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                lr_scheduler.step()
                global_step += 1
                _ema_update(ema_model, ddpm, min(ema_decay, (1 + global_step) / (10 + global_step)))
                if ema_cond is not None:
                    _ema_update(ema_cond, conditioning_layer, min(ema_decay, (1 + global_step) / (10 + global_step)))
            epoch_loss += loss.item() * gradient_accumulation_steps
            num_batches += 1
            if batch_callback:
                batch_callback(epoch, step + 1, len(train_batches), epoch_loss / num_batches)

        avg_loss = epoch_loss / max(num_batches, 1)
        history["epoch_losses"].append(avg_loss)
        if avg_loss < history["best_loss"]:
            history["best_loss"] = avg_loss
        save(checkpoint_dir / "latest.pt", epoch, avg_loss)
        if (epoch + 1) % save_every == 0:
            save(checkpoint_dir / f"epoch_{epoch + 1}.pt", epoch, avg_loss)
        if sample_dir and ((epoch + 1) % sample_every == 0 or epoch + 1 == epochs):
            save_sample_grid(
                ema_model, ema_cond, latent_dim, Path(sample_dir) / f"epoch_{epoch + 1:03d}.png",
                device, guidance_scale=guidance_scale,
            )
        if logger:
            logger.log_metric("diffusion_loss", avg_loss, step=epoch)
            logger.logger.info(
                f"epoch {epoch + 1}/{epochs} loss={avg_loss:.5f} lr={optimizer.param_groups[0]['lr']:.2e} "
                f"time={time.time() - started:.1f}s"
            )
        if progress_callback:
            progress_callback(epoch + 1, epochs, avg_loss)

    return history


def load_checkpoint(model, path, conditioning_layer=None, optimizer=None, device=torch.device("cpu")):
    """Backward-compatible helper used by older scripts."""
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    if conditioning_layer is not None and "conditioning_state_dict" in checkpoint:
        conditioning_layer.load_state_dict(checkpoint["conditioning_state_dict"])
    if optimizer is not None and "optimizer_state_dict" in checkpoint:
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    return {"epoch": checkpoint.get("epoch", 0), "loss": checkpoint.get("loss", 0)}
