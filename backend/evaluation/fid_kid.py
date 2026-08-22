"""TorchMetrics-backed FID/KID with explicit image range conversion."""

from __future__ import annotations

import torch
from torchmetrics.image.fid import FrechetInceptionDistance
from torchmetrics.image.kid import KernelInceptionDistance


def _uint8(images: torch.Tensor) -> torch.Tensor:
    if images.ndim != 4 or images.shape[1] != 3:
        raise ValueError("Expected images shaped (N, 3, H, W)")
    if not torch.isfinite(images).all():
        raise ValueError("Image tensor contains NaN or infinity")
    return images.clamp(0, 1).mul(255).round().to(torch.uint8)


def compute_fid_kid(
    real_images: torch.Tensor,
    generated_images: torch.Tensor,
    batch_size: int = 16,
    kid_subset_size: int = 100,
    device: torch.device = torch.device("cpu"),
) -> dict:
    """Compute identically preprocessed relative FID/KID for one configuration."""
    if len(real_images) < 2 or len(generated_images) < 2:
        raise ValueError("FID/KID require at least two real and two generated images")
    real_images = _uint8(real_images)
    generated_images = _uint8(generated_images)
    subset_size = min(kid_subset_size, len(real_images), len(generated_images))
    if subset_size < 2:
        raise ValueError("KID subset size must be at least two")

    fid = FrechetInceptionDistance(feature=2048, normalize=False).to(device)
    kid = KernelInceptionDistance(
        feature=2048, subset_size=subset_size, normalize=False
    ).to(device)
    for start in range(0, len(real_images), batch_size):
        batch = real_images[start : start + batch_size].to(device)
        fid.update(batch, real=True)
        kid.update(batch, real=True)
    for start in range(0, len(generated_images), batch_size):
        batch = generated_images[start : start + batch_size].to(device)
        fid.update(batch, real=False)
        kid.update(batch, real=False)
    kid_mean, kid_std = kid.compute()
    return {
        "fid": float(fid.compute().cpu()),
        "kid_mean": float(kid_mean.cpu()),
        "kid_std": float(kid_std.cpu()),
        "real_samples": len(real_images),
        "generated_samples": len(generated_images),
        "preprocessing": "RGB uint8 [0,255]; TorchMetrics Inception resize/feature path",
        "sample_size_caveat": (
            "Absolute FID/KID are noisy at small sample counts. Use these values "
            "for identically evaluated relative A/B/C comparison; 2,000+ images "
            "per set are recommended for more stable absolute estimates."
        ),
    }

