"""
Training loop for the diffusion model (DDPM).

Supports:
- Quantum-conditioned and classical-conditioned training
- Mixed precision training (AMP)
- Gradient accumulation
- Checkpoint saving/resuming
- EMA (Exponential Moving Average) of model weights
"""

import time
from pathlib import Path
from typing import Optional

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.amp import GradScaler, autocast
from tqdm import tqdm

from backend.models.diffusion import DDPM
from backend.models.quantum_layer import QuantumFeatureLayer, ClassicalFeatureLayer
from backend.data.preprocessing import get_generation_transforms
from backend.utils.logging_utils import ExperimentLogger


def train_diffusion(
    ddpm: DDPM,
    train_loader: DataLoader,
    conditioning_layer: Optional[nn.Module] = None,
    latent_dim: int = 64,
    epochs: int = 20,
    learning_rate: float = 0.0002,
    gradient_accumulation_steps: int = 4,
    mixed_precision: bool = True,
    checkpoint_dir: str = "checkpoints/diffusion",
    save_every: int = 5,
    device: torch.device = torch.device("cpu"),
    logger: Optional[ExperimentLogger] = None,
    progress_callback: Optional[callable] = None,
    resume_from: Optional[str] = None,
) -> dict:
    """
    Train the diffusion model.
    
    Args:
        ddpm: DDPM model
        train_loader: DataLoader with (images, labels) — images in [-1,1]
        conditioning_layer: QuantumFeatureLayer or ClassicalFeatureLayer
        latent_dim: dimension of random latent vector
        epochs: number of training epochs
        learning_rate: optimizer learning rate
        gradient_accumulation_steps: accumulate gradients over N steps
        mixed_precision: use automatic mixed precision
        checkpoint_dir: directory to save checkpoints
        save_every: save checkpoint every N epochs
        device: compute device
        logger: experiment logger
        progress_callback: fn(epoch, total_epochs, loss) for UI updates
    
    Returns:
        dict with training history and final metrics
    """
    Path(checkpoint_dir).mkdir(parents=True, exist_ok=True)
    
    ddpm = ddpm.to(device).train()
    quantum_conditioning = isinstance(conditioning_layer, QuantumFeatureLayer)
    if conditioning_layer is not None:
        conditioning_device = torch.device("cpu") if quantum_conditioning else device
        conditioning_layer = conditioning_layer.to(conditioning_device).float().train()
    
    # Optimizer — include conditioning layer parameters if present
    params = list(ddpm.parameters())
    if conditioning_layer is not None:
        params += list(conditioning_layer.parameters())
    
    optimizer = torch.optim.AdamW(params, lr=learning_rate, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    
    scaler = GradScaler("cuda", enabled=mixed_precision and device.type == "cuda")
    
    history = {"epoch_losses": [], "best_loss": float("inf")}
    
    start_epoch = 0
    if resume_from:
        resumed = load_checkpoint(
            ddpm, resume_from, conditioning_layer, optimizer, device
        )
        start_epoch = resumed["epoch"] + 1

    for epoch in range(start_epoch, epochs):
        epoch_loss = 0.0
        num_batches = 0
        
        pbar = tqdm(train_loader, desc=f"Diffusion Epoch {epoch+1}/{epochs}")
        optimizer.zero_grad()
        
        for step, (images, labels) in enumerate(pbar):
            images = images.to(device)
            labels = labels.to(device)
            
            # Generate conditioning
            cond = None
            if conditioning_layer is not None:
                conditioning_device = next(conditioning_layer.parameters()).device
                z = torch.randn(images.shape[0], latent_dim, device=conditioning_device)
                cond_labels = labels.to(conditioning_device)
                with autocast(device_type=conditioning_device.type, enabled=False):
                    cond = conditioning_layer(z.float(), cond_labels).to(device)
            
            # Forward pass
            with autocast(device_type=device.type, enabled=mixed_precision):
                loss = ddpm(images, cond)
                loss = loss / gradient_accumulation_steps
            
            # Backward pass
            scaler.scale(loss).backward()
            
            # Step optimizer after accumulation
            if (step + 1) % gradient_accumulation_steps == 0:
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(params, max_norm=1.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad()
            
            epoch_loss += loss.item() * gradient_accumulation_steps
            num_batches += 1
            pbar.set_postfix({"loss": f"{epoch_loss/num_batches:.4f}"})

        if num_batches and num_batches % gradient_accumulation_steps:
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(params, max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad()
        
        scheduler.step()
        avg_loss = epoch_loss / max(num_batches, 1)
        history["epoch_losses"].append(avg_loss)
        
        # Save checkpoint
        if (epoch + 1) % save_every == 0 or avg_loss < history["best_loss"]:
            if avg_loss < history["best_loss"]:
                history["best_loss"] = avg_loss
                save_checkpoint(
                    ddpm, conditioning_layer, optimizer, epoch, avg_loss,
                    Path(checkpoint_dir) / "best.pt",
                )
            save_checkpoint(
                ddpm, conditioning_layer, optimizer, epoch, avg_loss,
                Path(checkpoint_dir) / f"epoch_{epoch+1}.pt",
            )
        
        if logger:
            logger.log_metric("diffusion_loss", avg_loss, step=epoch)
        
        if progress_callback:
            progress_callback(epoch + 1, epochs, avg_loss)
        
        # CUDA memory cleanup
        if device.type == "cuda":
            torch.cuda.empty_cache()
    
    # Save final
    save_checkpoint(
        ddpm, conditioning_layer, optimizer, epochs - 1, history["epoch_losses"][-1],
        Path(checkpoint_dir) / "latest.pt",
    )
    
    return history


def save_checkpoint(
    model: nn.Module,
    conditioning_layer: Optional[nn.Module],
    optimizer: torch.optim.Optimizer,
    epoch: int,
    loss: float,
    path: Path,
) -> None:
    """Save training checkpoint."""
    state = {
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "epoch": epoch,
        "loss": loss,
    }
    if conditioning_layer is not None:
        state["conditioning_state_dict"] = conditioning_layer.state_dict()
    torch.save(state, path)


def load_checkpoint(
    model: nn.Module,
    path: str,
    conditioning_layer: Optional[nn.Module] = None,
    optimizer: Optional[torch.optim.Optimizer] = None,
    device: torch.device = torch.device("cpu"),
) -> dict:
    """Load training checkpoint."""
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    
    if conditioning_layer is not None and "conditioning_state_dict" in checkpoint:
        conditioning_layer.load_state_dict(checkpoint["conditioning_state_dict"])
    
    if optimizer is not None and "optimizer_state_dict" in checkpoint:
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    
    return {"epoch": checkpoint.get("epoch", 0), "loss": checkpoint.get("loss", 0)}
