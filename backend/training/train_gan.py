"""
Training loop for the GAN refinement network.

Trains the refiner (generator) and discriminator alternately.

Loss:
    L_G = λ_adv × L_adversarial + λ_perc × L_perceptual + λ_content × L_content
    L_D = LSGAN/hinge discriminator loss
"""

import time
from pathlib import Path
from typing import Optional

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.cuda.amp import GradScaler, autocast
from tqdm import tqdm

from backend.models.gan import RefinementGAN
from backend.models.diffusion import DDPM
from backend.utils.logging_utils import ExperimentLogger


def train_gan(
    gan: RefinementGAN,
    real_loader: DataLoader,
    diffusion_model: DDPM,
    conditioning_layer: Optional[nn.Module] = None,
    latent_dim: int = 64,
    epochs: int = 20,
    gradient_accumulation_steps: int = 4,
    mixed_precision: bool = True,
    checkpoint_dir: str = "checkpoints/gan",
    save_every: int = 5,
    device: torch.device = torch.device("cpu"),
    logger: Optional[ExperimentLogger] = None,
    progress_callback: Optional[callable] = None,
) -> dict:
    """
    Train the GAN refinement network.
    
    Uses diffusion model to generate images for the refiner,
    and trains discriminator on real vs refined images.
    """
    Path(checkpoint_dir).mkdir(parents=True, exist_ok=True)
    
    gan = gan.to(device).train()
    diffusion_model = diffusion_model.to(device).eval()
    if conditioning_layer is not None:
        conditioning_layer = conditioning_layer.to(device).eval()
    
    # Separate optimizers for G and D
    opt_g = torch.optim.Adam(
        gan.generator.parameters(),
        lr=gan.lambda_adv * 0.0002,  # Scale by config
        betas=(0.5, 0.999),
    )
    opt_d = torch.optim.Adam(
        gan.discriminator.parameters(),
        lr=0.0002,
        betas=(0.5, 0.999),
    )
    
    scaler_g = GradScaler(enabled=mixed_precision and device.type == "cuda")
    scaler_d = GradScaler(enabled=mixed_precision and device.type == "cuda")
    
    history = {
        "g_losses": [], "d_losses": [],
        "adv_losses": [], "perc_losses": [], "content_losses": [],
    }
    
    for epoch in range(epochs):
        epoch_g_loss = 0.0
        epoch_d_loss = 0.0
        num_batches = 0
        
        pbar = tqdm(real_loader, desc=f"GAN Epoch {epoch+1}/{epochs}")
        
        for step, (real_images, labels) in enumerate(pbar):
            real_images = real_images.to(device)
            labels = labels.to(device)
            batch_size = real_images.shape[0]
            
            # Generate diffusion images for this batch
            with torch.no_grad():
                cond = None
                if conditioning_layer is not None:
                    z = torch.randn(batch_size, latent_dim, device=device)
                    cond = conditioning_layer(z, labels)
                
                diffusion_output = diffusion_model.sample(
                    batch_size=batch_size,
                    cond=cond,
                    method="ddim",
                    ddim_steps=20,  # Fast sampling for training
                    device=device,
                )
            
            # --- Train Discriminator ---
            opt_d.zero_grad()
            with autocast(device_type=device.type, enabled=mixed_precision):
                d_losses = gan.compute_discriminator_loss(real_images, diffusion_output)
                d_loss = d_losses["total"] / gradient_accumulation_steps
            
            scaler_d.scale(d_loss).backward()
            
            if (step + 1) % gradient_accumulation_steps == 0:
                scaler_d.step(opt_d)
                scaler_d.update()
                opt_d.zero_grad()
            
            # --- Train Generator ---
            opt_g.zero_grad()
            with autocast(device_type=device.type, enabled=mixed_precision):
                g_losses = gan.compute_generator_loss(diffusion_output, real_images)
                g_loss = g_losses["total"] / gradient_accumulation_steps
            
            scaler_g.scale(g_loss).backward()
            
            if (step + 1) % gradient_accumulation_steps == 0:
                scaler_g.step(opt_g)
                scaler_g.update()
                opt_g.zero_grad()
            
            epoch_g_loss += g_losses["total"].item()
            epoch_d_loss += d_losses["total"].item()
            num_batches += 1
            
            pbar.set_postfix({
                "G": f"{epoch_g_loss/num_batches:.3f}",
                "D": f"{epoch_d_loss/num_batches:.3f}",
            })
        
        avg_g = epoch_g_loss / max(num_batches, 1)
        avg_d = epoch_d_loss / max(num_batches, 1)
        history["g_losses"].append(avg_g)
        history["d_losses"].append(avg_d)
        
        # Save checkpoint
        if (epoch + 1) % save_every == 0:
            torch.save({
                "generator_state_dict": gan.generator.state_dict(),
                "discriminator_state_dict": gan.discriminator.state_dict(),
                "opt_g_state_dict": opt_g.state_dict(),
                "opt_d_state_dict": opt_d.state_dict(),
                "epoch": epoch,
            }, Path(checkpoint_dir) / f"epoch_{epoch+1}.pt")
        
        if logger:
            logger.log_metrics({"gan_g_loss": avg_g, "gan_d_loss": avg_d}, step=epoch)
        
        if progress_callback:
            progress_callback(epoch + 1, epochs, avg_g)
        
        if device.type == "cuda":
            torch.cuda.empty_cache()
    
    # Save final
    torch.save({
        "generator_state_dict": gan.generator.state_dict(),
        "discriminator_state_dict": gan.discriminator.state_dict(),
        "epoch": epochs - 1,
    }, Path(checkpoint_dir) / "latest.pt")
    
    return history
