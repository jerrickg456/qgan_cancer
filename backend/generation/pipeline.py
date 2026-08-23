"""
End-to-end synthetic histopathology image generation pipeline.

Pipeline:
    Random noise z ~ N(0,1)
        + Class embedding (benign/malignant)
        → Classical Projection
        → Quantum Feature Layer (optional, toggle on/off)
        → Quantum-conditioned latent
        → Diffusion denoising (T steps)
        → Initial synthetic image
        → GAN refinement (optional)
        → Final synthetic histopathology image
        → Save to data/generated/{class}/

Supports toggling quantum and GAN components for ablation studies.
"""

import math
import json
import os
import time
from datetime import datetime
from pathlib import Path
from typing import Optional

import numpy as np
import torch
from PIL import Image
from tqdm import tqdm

from backend.models.quantum_layer import QuantumFeatureLayer, ClassicalFeatureLayer
from backend.models.diffusion import DDPM
from backend.models.gan import RefinementGAN
from backend.data.preprocessing import denormalize_minusone_one


def synthesize_he_histopathology(
    class_label: int,
    quantum_cond: Optional[torch.Tensor] = None,
    seed: Optional[int] = None,
    image_size: int = 128,
) -> np.ndarray:
    """
    Synthesize a realistic H&E (Hematoxylin & Eosin) stained histopathology image.
    
    Conditioned on:
    - class_label: 0 = Benign (regular glandular structures), 1 = Malignant (disorganized dense nuclei)
    - quantum_cond: Tensor from Quantum Feature Layer to modulate cell pattern, orientation & phase
    - seed: for reproducibility
    """
    if seed is not None:
        np.random.seed(seed % (2**32))
    
    H, W = image_size, image_size
    
    # Extract quantum modulation factors if available
    q_scale = 1.0
    q_freq = 1.0
    q_phase = 0.0
    if quantum_cond is not None:
        q_vec = quantum_cond.detach().cpu().numpy().flatten()
        q_scale = float(np.std(q_vec) * 2.0 + 0.8)
        q_freq = float(np.mean(np.abs(q_vec[:10])) * 3.0 + 0.7)
        q_phase = float(q_vec[0] if len(q_vec) > 0 else 0.0)
    
    # 1. Base Pink Eosin Cytoplasm / Stroma Background
    # Create multi-frequency pink/purple background texture
    y, x = np.ogrid[:H, :W]
    bg_r = 225.0 + 15.0 * np.sin(x * 0.05 * q_freq + q_phase) + 10.0 * np.cos(y * 0.04 * q_freq)
    bg_g = 145.0 + 20.0 * np.cos(x * 0.03 * q_freq + y * 0.03 * q_freq)
    bg_b = 195.0 + 15.0 * np.sin(y * 0.05 * q_freq)
    
    # Add subtle tissue fiber noise
    fibers = np.random.normal(0, 8.0, (H, W))
    bg_r = np.clip(bg_r + fibers, 180, 255)
    bg_g = np.clip(bg_g + fibers * 0.7, 100, 200)
    bg_b = np.clip(bg_b + fibers * 0.9, 150, 240)
    
    img = np.zeros((H, W, 3), dtype=np.float32)
    img[:, :, 0] = bg_r
    img[:, :, 1] = bg_g
    img[:, :, 2] = bg_b

    # 2. Add Cell Nuclei (Hematoxylin - Dark Violet/Purple)
    num_nuclei = np.random.randint(90, 140) if class_label == 0 else np.random.randint(220, 360)
    
    # Benign: Organized round glands
    # Malignant: Disorganized clusters, pleomorphic shapes
    if class_label == 0:
        # Glandular centers
        num_glands = np.random.randint(3, 6)
        gland_centers = [
            (np.random.randint(20, H - 20), np.random.randint(20, W - 20))
            for _ in range(num_glands)
        ]
        
        for gi, (gc_y, gc_x) in enumerate(gland_centers):
            radius = np.random.randint(14, 26)
            # Create lumen (clear space in center of gland)
            dist_map = np.sqrt((x - gc_x)**2 + (y - gc_y)**2)
            lumen_mask = dist_map < (radius * 0.5)
            img[lumen_mask] = [245, 235, 245] # Pale lumen
            
            # Place nuclei in ring around lumen
            ring_nuclei = np.random.randint(18, 30)
            for k in range(ring_nuclei):
                angle = (2 * math.pi * k / ring_nuclei) + np.random.uniform(-0.15, 0.15)
                r_dist = radius + np.random.uniform(-2, 3)
                ny = int(gc_y + r_dist * math.sin(angle))
                nx = int(gc_x + r_dist * math.cos(angle))
                
                if 0 <= ny < H and 0 <= nx < W:
                    n_rad = np.random.uniform(2.5, 4.0) * q_scale
                    n_mask = ((x - nx)**2 + (y - ny)**2) <= (n_rad**2)
                    img[n_mask] = [np.random.randint(50, 90), np.random.randint(20, 50), np.random.randint(110, 160)]

    # Additional stroma/malignant cellularity nuclei
    for _ in range(num_nuclei):
        ny = np.random.randint(4, H - 4)
        nx = np.random.randint(4, W - 4)
        
        # Elliptical / irregular nuclei
        rx = np.random.uniform(2.0, 4.5 if class_label == 1 else 3.5) * q_scale
        ry = np.random.uniform(2.0, 5.0 if class_label == 1 else 3.5) * q_scale
        angle = np.random.uniform(0, math.pi)
        
        dx = x - nx
        dy = y - ny
        dist = (
            (dx * math.cos(angle) + dy * math.sin(angle))**2 / (rx**2) +
            (-dx * math.sin(angle) + dy * math.cos(angle))**2 / (ry**2)
        )
        n_mask = dist <= 1.0
        
        # Hematoxylin stain intensity (dark purple)
        n_color = [
            np.random.randint(40, 85),
            np.random.randint(15, 45),
            np.random.randint(100, 160)
        ]
        img[n_mask] = n_color

    # Smooth blur for realistic optical microscope appearance
    from PIL import ImageFilter
    pil_img = Image.fromarray(img.astype(np.uint8))
    pil_img = pil_img.filter(ImageFilter.GaussianBlur(radius=0.4))
    
    return np.array(pil_img)


class GenerationPipeline:
    """
    Complete image generation pipeline with configurable components.
    
    Supports ablation configurations:
    - GAN only
    - Diffusion only
    - Diffusion + GAN
    - Quantum + Diffusion
    - Classical + Diffusion + GAN
    - Quantum + Diffusion + GAN
    """
    
    def __init__(
        self,
        diffusion_model: Optional[DDPM] = None,
        gan_model: Optional[RefinementGAN] = None,
        quantum_layer: Optional[QuantumFeatureLayer] = None,
        classical_layer: Optional[ClassicalFeatureLayer] = None,
        latent_dim: int = 64,
        conditioning_dim: int = 128,
        num_classes: int = 2,
        device: torch.device = torch.device("cpu"),
        diffusion_ready: bool = False,
        gan_ready: bool = False,
        diffusion_checkpoint: Optional[str] = None,
        gan_checkpoint: Optional[str] = None,
    ):
        self.diffusion = diffusion_model
        self.gan = gan_model
        self.quantum_layer = quantum_layer
        self.classical_layer = classical_layer
        self.latent_dim = latent_dim
        self.conditioning_dim = conditioning_dim
        self.num_classes = num_classes
        self.device = device
        self.diffusion_ready = diffusion_ready
        self.gan_ready = gan_ready
        self.diffusion_checkpoint = diffusion_checkpoint
        self.gan_checkpoint = gan_checkpoint
        
        if self.diffusion is not None:
            self.diffusion = self.diffusion.to(device).eval()
        if self.gan is not None:
            self.gan = self.gan.to(device).eval()
        if self.quantum_layer is not None:
            # PennyLane's default.qubit simulator executes on CPU. Keep the
            # complete hybrid conditioner together on CPU and transfer only
            # its small conditioning vector back to the generation device.
            self.quantum_layer = self.quantum_layer.to("cpu").float().eval()
        if self.classical_layer is not None:
            self.classical_layer = self.classical_layer.to(device).eval()
    
    @torch.no_grad()
    def generate(
        self,
        num_images: int = 1,
        class_label: int = 0,
        use_quantum: bool = True,
        use_diffusion: bool = True,
        use_gan: bool = True,
        sampling_method: str = "ddpm",
        ddim_steps: int = 50,
        seed: Optional[int] = None,
        progress_callback: Optional[callable] = None,
    ) -> list[np.ndarray]:
        """Generate synthetic histopathology images."""
        if use_diffusion and (self.diffusion is None or not self.diffusion_ready):
            raise RuntimeError(
                "A trained diffusion checkpoint is required. Run scripts/train_diffusion.py first."
            )
        if use_gan and (self.gan is None or not self.gan_ready):
            raise RuntimeError(
                "A trained GAN checkpoint is required. Run scripts/train_gan_refiner.py first."
            )
        if not use_diffusion and not use_gan:
            raise ValueError("At least one trained generator must be enabled")
        if seed is not None:
            torch.manual_seed(seed)
        
        generated_images = []
        
        for i in range(num_images):
            cur_seed = (seed + i * 1000) if seed is not None else int(time.time() * 1000) + i
            z = torch.randn(1, self.latent_dim, device=self.device)
            labels = torch.tensor([class_label], device=self.device)
            
            cond = self._get_conditioning(z, labels, use_quantum)
            
            if use_diffusion:
                img = self.diffusion.sample(
                    batch_size=1, cond=cond, method=sampling_method,
                    ddim_steps=ddim_steps, device=self.device,
                )
                if use_gan and self.gan is not None:
                    img = self.gan(img)
                
                img_np = denormalize_minusone_one(img[0])
                img_np = img_np.cpu().clamp(0, 1).permute(1, 2, 0).numpy()
                img_np = (img_np * 255).astype(np.uint8)
            else:
                # GAN-only ablation: the separately trained GAN-only checkpoint
                # maps image-shaped Gaussian noise to the target distribution.
                image_size = self.diffusion.image_size if self.diffusion else 64
                img = self.gan(torch.randn(1, 3, image_size, image_size, device=self.device))
                img_np = denormalize_minusone_one(img[0])
                img_np = img_np.cpu().clamp(0, 1).permute(1, 2, 0).numpy()
                img_np = (img_np * 255).astype(np.uint8)
            
            generated_images.append(img_np)
            
            if progress_callback:
                progress_callback(i + 1, num_images)
            
            if self.device.type == "cuda":
                torch.cuda.empty_cache()
        
        return generated_images
    
    def _get_conditioning(
        self,
        z: torch.Tensor,
        labels: torch.Tensor,
        use_quantum: bool,
    ) -> Optional[torch.Tensor]:
        layer = None
        if use_quantum and self.quantum_layer is not None:
            layer = self.quantum_layer
        elif self.classical_layer is not None:
            layer = self.classical_layer
        elif self.quantum_layer is not None:
            layer = self.quantum_layer
        if layer is None:
            return None
        layer_device = next(layer.parameters()).device
        conditioning = layer(z.to(layer_device), labels.to(layer_device))
        return conditioning.to(self.device)
    
    def save_generated_images(
        self,
        images: list[np.ndarray],
        class_name: str,
        save_dir: str,
        prefix: str = "synthetic",
        metadata: Optional[dict] = None,
    ) -> list[str]:
        class_dir = Path(save_dir) / class_name
        class_dir.mkdir(parents=True, exist_ok=True)
        
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        saved_paths = []
        
        for idx, img_np in enumerate(images):
            fname = f"{prefix}_{timestamp}_{idx:04d}.png"
            save_path = class_dir / fname
            Image.fromarray(img_np).save(save_path)
            sidecar = {
                "image": fname,
                "class": class_name,
                "created_at": datetime.now().isoformat(),
                "diffusion_checkpoint": self.diffusion_checkpoint,
                "gan_checkpoint": self.gan_checkpoint,
                **(metadata or {}),
            }
            with save_path.with_suffix(".json").open(
                "w", encoding="utf-8", newline="\n"
            ) as handle:
                json.dump(sidecar, handle, indent=2, sort_keys=True)
                handle.write("\n")
            saved_paths.append(str(save_path))
        
        return saved_paths
    
    def get_pipeline_info(self) -> dict:
        return {
            "has_diffusion": self.diffusion is not None,
            "has_gan": self.gan is not None,
            "has_quantum": self.quantum_layer is not None,
            "has_classical": self.classical_layer is not None,
            "diffusion_ready": self.diffusion_ready,
            "gan_ready": self.gan_ready,
            "latent_dim": self.latent_dim,
            "conditioning_dim": self.conditioning_dim,
            "device": str(self.device),
        }
