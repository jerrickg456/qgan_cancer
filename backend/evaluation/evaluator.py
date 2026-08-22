"""
Unified evaluator that runs all evaluation metrics and produces
a comprehensive results report.
"""

import json
from pathlib import Path
from typing import Optional

import numpy as np
import torch

from backend.evaluation.metrics import (
    InceptionFeatureExtractor,
    compute_fid,
    compute_kid,
    compute_feature_diversity,
    compute_classification_metrics,
)
from backend.evaluation.realism_test import run_realism_test
from backend.evaluation.memorization_check import MemorizationChecker


class Evaluator:
    """
    Unified evaluator for the complete pipeline.
    
    Runs generative metrics (FID, KID, diversity), realism test,
    memorization check, and classification metrics.
    """
    
    def __init__(self, device: torch.device = torch.device("cpu")):
        self.device = device
        self._inception = None  # Lazy initialization
        self._memorization_checker = None
    
    def evaluate_generation(
        self,
        real_images: torch.Tensor,
        generated_images: torch.Tensor,
        batch_size: int = 16,
        run_realism: bool = True,
        run_memorization: bool = True,
        top_k_memorization: int = 5,
    ) -> dict:
        """
        Evaluate generated image quality.
        
        Args:
            real_images: (N, 3, H, W) in [0, 1] range
            generated_images: (M, 3, H, W) in [0, 1] range
        """
        results = {"status": "completed"}
        
        # Extract inception features
        if self._inception is None:
            self._inception = InceptionFeatureExtractor(self.device)
        
        real_feats = self._inception.extract(real_images, batch_size)
        gen_feats = self._inception.extract(generated_images, batch_size)
        
        # FID
        results["fid"] = compute_fid(real_feats, gen_feats)
        
        # KID
        kid_mean, kid_std = compute_kid(
            real_feats, gen_feats,
            subset_size=min(100, len(real_feats), len(gen_feats)),
        )
        results["kid_mean"] = kid_mean
        results["kid_std"] = kid_std
        
        # Diversity
        results["diversity"] = compute_feature_diversity(gen_feats)
        
        # Realism test
        if run_realism:
            results["realism_test"] = run_realism_test(
                real_images, generated_images,
                device=self.device,
            )
        
        # Memorization check
        if run_memorization:
            if self._memorization_checker is None:
                self._memorization_checker = MemorizationChecker(self.device)
            results["memorization_check"] = self._memorization_checker.check(
                real_images, generated_images,
                top_k=top_k_memorization,
            )
        
        return results
    
    def evaluate_classifier(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        y_prob: Optional[np.ndarray] = None,
        num_classes: int = 2,
    ) -> dict:
        """Evaluate classifier performance."""
        return compute_classification_metrics(y_true, y_pred, y_prob, num_classes)
    
    def save_results(self, results: dict, save_path: str) -> None:
        """Save evaluation results to JSON."""
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        with open(save_path, "w") as f:
            json.dump(results, f, indent=2, default=str)
    
    def load_results(self, load_path: str) -> Optional[dict]:
        """Load evaluation results from JSON."""
        path = Path(load_path)
        if not path.exists():
            return None
        with open(path, "r") as f:
            return json.load(f)
