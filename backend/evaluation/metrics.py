"""
Evaluation metrics for synthetic image quality and classification performance.

Primary generative metrics (lower is better):
- FID (Fréchet Inception Distance)
- KID (Kernel Inception Distance)

Additional:
- Feature-space diversity
- Generative precision/recall

Optional reference metrics (only when paired comparison exists):
- SSIM, PSNR — clearly labeled as reconstruction-oriented

Classification metrics:
- Accuracy, Precision, Recall/Sensitivity, Specificity
- F1-score, ROC-AUC, Confusion Matrix, ROC Curve
"""

from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, roc_curve,
)
from torchmetrics.image import (
    StructuralSimilarityIndexMeasure,
    PeakSignalNoiseRatio,
)
import torchvision.models as models


class InceptionFeatureExtractor:
    """
    Extract features from InceptionV3 for FID/KID computation.
    
    Memory-efficient batch processing for 4GB VRAM.
    """
    
    def __init__(self, device: torch.device = torch.device("cpu")):
        self.device = device
        
        # Load InceptionV3 and extract features before final pool
        inception = models.inception_v3(
            weights=models.Inception_V3_Weights.IMAGENET1K_V1
        )
        inception.eval()
        
        # Remove the final layers, keep up to mixed7c (2048-dim features)
        self.model = nn.Sequential(
            inception.Conv2d_1a_3x3,
            inception.Conv2d_2a_3x3,
            inception.Conv2d_2b_3x3,
            nn.MaxPool2d(3, stride=2),
            inception.Conv2d_3b_1x1,
            inception.Conv2d_4a_3x3,
            nn.MaxPool2d(3, stride=2),
            inception.Mixed_5b,
            inception.Mixed_5c,
            inception.Mixed_5d,
            inception.Mixed_6a,
            inception.Mixed_6b,
            inception.Mixed_6c,
            inception.Mixed_6d,
            inception.Mixed_6e,
            inception.Mixed_7a,
            inception.Mixed_7b,
            inception.Mixed_7c,
            nn.AdaptiveAvgPool2d((1, 1)),
        ).to(device).eval()
        
        for param in self.model.parameters():
            param.requires_grad = False
    
    @torch.no_grad()
    def extract(
        self,
        images: torch.Tensor,
        batch_size: int = 16,
    ) -> np.ndarray:
        """
        Extract 2048-dim features from images.
        
        Args:
            images: (N, 3, H, W) in [0, 1] range
            batch_size: process in batches for memory
        
        Returns:
            (N, 2048) feature array
        """
        # Resize to 299×299 for InceptionV3
        if images.shape[2] != 299 or images.shape[3] != 299:
            images = F.interpolate(images, size=(299, 299), mode="bilinear", align_corners=False)
        
        features_list = []
        dataset = TensorDataset(images)
        loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
        
        for (batch,) in loader:
            batch = batch.to(self.device)
            feats = self.model(batch).squeeze(-1).squeeze(-1)
            features_list.append(feats.cpu().numpy())
            
            if self.device.type == "cuda":
                torch.cuda.empty_cache()
        
        return np.concatenate(features_list, axis=0)


def compute_fid(
    real_features: np.ndarray,
    fake_features: np.ndarray,
) -> float:
    """
    Compute Fréchet Inception Distance between real and generated features.
    
    FID = ||μ_r - μ_f||² + Tr(Σ_r + Σ_f - 2(Σ_r·Σ_f)^{1/2})
    
    Lower is better.
    """
    from scipy import linalg
    
    mu_r = real_features.mean(axis=0)
    mu_f = fake_features.mean(axis=0)
    sigma_r = np.cov(real_features, rowvar=False)
    sigma_f = np.cov(fake_features, rowvar=False)
    
    diff = mu_r - mu_f
    
    # Product of covariances
    covmean, _ = linalg.sqrtm(sigma_r @ sigma_f, disp=False)
    
    # Handle numerical issues
    if np.iscomplexobj(covmean):
        covmean = covmean.real
    
    fid = diff @ diff + np.trace(sigma_r + sigma_f - 2 * covmean)
    return float(fid)


def compute_kid(
    real_features: np.ndarray,
    fake_features: np.ndarray,
    subset_size: int = 100,
    num_subsets: int = 10,
) -> tuple[float, float]:
    """
    Compute Kernel Inception Distance.
    
    KID is an unbiased estimator (unlike FID) and works better
    with smaller sample sizes.
    
    Returns: (mean_kid, std_kid)
    Lower is better.
    """
    n_real = len(real_features)
    n_fake = len(fake_features)
    subset_size = min(subset_size, n_real, n_fake)
    
    kids = []
    for _ in range(num_subsets):
        real_idx = np.random.choice(n_real, subset_size, replace=False)
        fake_idx = np.random.choice(n_fake, subset_size, replace=False)
        
        real_sub = real_features[real_idx]
        fake_sub = fake_features[fake_idx]
        
        # Polynomial kernel: k(x,y) = (x·y/d + 1)³
        d = real_sub.shape[1]
        
        k_rr = (real_sub @ real_sub.T / d + 1) ** 3
        k_ff = (fake_sub @ fake_sub.T / d + 1) ** 3
        k_rf = (real_sub @ fake_sub.T / d + 1) ** 3
        
        # Unbiased MMD²
        n = subset_size
        kid = (
            (k_rr.sum() - np.diag(k_rr).sum()) / (n * (n - 1))
            + (k_ff.sum() - np.diag(k_ff).sum()) / (n * (n - 1))
            - 2 * k_rf.mean()
        )
        kids.append(float(kid))
    
    return float(np.mean(kids)), float(np.std(kids))


def compute_feature_diversity(features: np.ndarray) -> float:
    """
    Compute feature-space diversity of generated images.
    
    Higher indicates more diverse generation (less mode collapse).
    Uses average pairwise distance in feature space.
    """
    from scipy.spatial.distance import pdist
    
    if len(features) < 2:
        return 0.0
    
    # Subsample if too many for efficiency
    if len(features) > 200:
        idx = np.random.choice(len(features), 200, replace=False)
        features = features[idx]
    
    distances = pdist(features, metric="cosine")
    return float(np.mean(distances))


def compute_classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: Optional[np.ndarray] = None,
    num_classes: int = 2,
) -> dict:
    """
    Compute comprehensive classification metrics.
    
    Returns: accuracy, precision, recall, specificity, f1, roc_auc,
             confusion_matrix, roc_curve data
    """
    avg = "binary" if num_classes == 2 else "macro"
    
    metrics = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, average=avg, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, average=avg, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, average=avg, zero_division=0)),
        "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),
    }
    
    # Specificity (for binary)
    if num_classes == 2:
        cm = confusion_matrix(y_true, y_pred)
        if cm.shape == (2, 2):
            tn, fp, fn, tp = cm.ravel()
            metrics["specificity"] = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0
            metrics["sensitivity"] = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
    
    # ROC-AUC
    if y_prob is not None:
        try:
            if num_classes == 2:
                prob_positive = y_prob[:, 1] if y_prob.ndim > 1 else y_prob
                metrics["roc_auc"] = float(roc_auc_score(y_true, prob_positive))
                fpr, tpr, thresholds = roc_curve(y_true, prob_positive)
                metrics["roc_curve"] = {
                    "fpr": fpr.tolist(),
                    "tpr": tpr.tolist(),
                }
            else:
                metrics["roc_auc"] = float(
                    roc_auc_score(y_true, y_prob, multi_class="ovr", average="macro")
                )
        except Exception:
            metrics["roc_auc"] = None
    
    return metrics


# Optional reference metrics (for paired comparisons only)

def compute_ssim(
    images1: torch.Tensor,
    images2: torch.Tensor,
) -> float:
    """
    Compute SSIM between paired image sets.
    
    NOTE: This is a reconstruction-oriented metric. Only meaningful
    when a paired/reference comparison exists. Do NOT use as primary
    evidence of synthetic image realism.
    """
    ssim = StructuralSimilarityIndexMeasure(data_range=1.0)
    return float(ssim(images1, images2))


def compute_psnr(
    images1: torch.Tensor,
    images2: torch.Tensor,
) -> float:
    """
    Compute PSNR between paired image sets.
    
    NOTE: Reconstruction-oriented metric only.
    """
    psnr = PeakSignalNoiseRatio(data_range=1.0)
    return float(psnr(images1, images2))
