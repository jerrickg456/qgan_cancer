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
        guidance_scale: float = 1.0,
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
        generator = torch.Generator(device="cpu")
        generator.manual_seed(int(seed) if seed is not None else int(time.time() * 1000) % (2**31))
        generated_images: list[np.ndarray] = []
        batch_size = 8
        produced = 0
        while produced < num_images:
            count = min(batch_size, num_images - produced)
            z = torch.randn(count, self.latent_dim, generator=generator)
            labels = torch.full((count,), int(class_label), dtype=torch.long)
            # Seed the device RNG from the CPU generator so sampling noise is reproducible.
            torch.manual_seed(int(torch.randint(0, 2**31 - 1, (1,), generator=generator)))

            if use_diffusion:
                cond = self._get_conditioning(z, labels, use_quantum)
                img = self.diffusion.sample(
                    batch_size=count, cond=cond, method=sampling_method,
                    ddim_steps=ddim_steps, device=self.device, guidance_scale=guidance_scale,
                )
                if use_gan and self.gan is not None:
                    img = self.gan(img)
            else:
                # GAN-only ablation: the separately trained GAN-only checkpoint
                # maps image-shaped Gaussian noise to the target distribution.
                image_size = self.diffusion.image_size if self.diffusion else 64
                noise = torch.randn(count, 3, image_size, image_size, generator=generator)
                img = self.gan(noise.to(self.device))

            batch_np = denormalize_minusone_one(img.float()).clamp(0, 1)
            batch_np = (batch_np.permute(0, 2, 3, 1).cpu().numpy() * 255).round().astype(np.uint8)
            generated_images.extend(list(batch_np))
            produced += count
            if progress_callback:
                progress_callback(produced, num_images)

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
        
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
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
