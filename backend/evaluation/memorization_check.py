"""
Memorization / nearest-neighbor check for synthetic images.

Ensures generated images are novel and not simply reproducing training images.

For each generated image:
1. Extract features using a pretrained encoder
2. Find its nearest real training image
3. Report feature-space distance
4. Flag suspiciously similar pairs

This is a privacy/novelty diagnostic, not a formal privacy guarantee.
"""

import numpy as np
import torch
import torch.nn as nn
import torchvision.models as models
from torchvision.transforms.functional import normalize
from torch.utils.data import DataLoader, TensorDataset
from scipy.spatial.distance import cdist


class MemorizationChecker:
    """Check if generated images memorize training data."""
    
    def __init__(self, device: torch.device = torch.device("cpu")):
        self.device = device
        
        # Use EfficientNet-B0 features as encoder
        backbone = models.efficientnet_b0(
            weights=models.EfficientNet_B0_Weights.IMAGENET1K_V1
        )
        # Remove classifier, keep feature extractor
        self.encoder = nn.Sequential(
            backbone.features,
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
        ).to(device).eval()
        
        for param in self.encoder.parameters():
            param.requires_grad = False
    
    @torch.no_grad()
    def extract_features(
        self,
        images: torch.Tensor,
        batch_size: int = 16,
    ) -> np.ndarray:
        """Extract features from images."""
        features = []
        dataset = TensorDataset(images)
        loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
        
        for (batch,) in loader:
            batch = normalize(
                batch.to(self.device),
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225],
            )
            feats = self.encoder(batch)
            features.append(feats.cpu().numpy())
        
        return np.concatenate(features, axis=0)
    
    def check(
        self,
        real_images: torch.Tensor,
        generated_images: torch.Tensor,
        top_k: int = 5,
        batch_size: int = 16,
        warning_threshold: float = 0.05,
    ) -> dict:
        """
        Run memorization check.
        
        Args:
            real_images: (N, 3, H, W) training images
            generated_images: (M, 3, H, W) generated images
            top_k: number of closest generated images to report
        
        Returns:
            dict with distances, nearest pairs, statistics
        """
        # Extract features
        real_feats = self.extract_features(real_images, batch_size)
        gen_feats = self.extract_features(generated_images, batch_size)
        
        # Compute pairwise cosine distances
        distances = cdist(gen_feats, real_feats, metric="cosine")
        
        # For each generated image, find nearest real image
        nearest_idx = distances.argmin(axis=1)
        nearest_dist = distances.min(axis=1)
        
        # Find top-K most similar pairs (potential memorization)
        top_k_actual = min(top_k, len(nearest_dist))
        suspicious_idx = np.argsort(nearest_dist)[:top_k_actual]
        
        pairs = []
        for idx in suspicious_idx:
            pairs.append({
                "generated_idx": int(idx),
                "nearest_real_idx": int(nearest_idx[idx]),
                "cosine_distance": float(nearest_dist[idx]),
            })
        
        # Statistics
        result = {
            "mean_distance": float(np.mean(nearest_dist)),
            "median_distance": float(np.median(nearest_dist)),
            "min_distance": float(np.min(nearest_dist)),
            "max_distance": float(np.max(nearest_dist)),
            "std_distance": float(np.std(nearest_dist)),
            "suspicious_pairs": pairs,
            "all_distances": nearest_dist.tolist(),
            "warning_threshold": warning_threshold,
            "flagged_near_duplicates": int((nearest_dist <= warning_threshold).sum()),
            "interpretation": _interpret_memorization(float(np.min(nearest_dist))),
            "disclaimer": (
                "This is a memorization/novelty diagnostic. Low distances "
                "suggest potential memorization of training data. "
                "This does not provide formal privacy guarantees."
            ),
        }
        
        return result


def _interpret_memorization(min_distance: float) -> str:
    """Interpret memorization check results."""
    if min_distance > 0.3:
        return "Good — generated images appear novel and distinct from training data."
    elif min_distance > 0.15:
        return "Moderate — some generated images share similarities with training data."
    elif min_distance > 0.05:
        return "Concerning — generated images closely resemble some training images."
    else:
        return "Warning — potential memorization detected. Review suspicious pairs."
