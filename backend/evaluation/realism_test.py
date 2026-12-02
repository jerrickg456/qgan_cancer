"""
Real vs Synthetic Discriminator Test.

Trains a separate lightweight CNN to classify REAL vs SYNTHETIC images
as an auxiliary diagnostic for generation quality.

IMPORTANT:
- The generator is NOT optimized against this classifier (no evaluation leakage)
- This is an auxiliary diagnostic, not proof of medical validity
- High accuracy means synthetic images are easily distinguishable from real
- ~50% accuracy suggests synthetic images are indistinguishable (ideal)
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score


class RealismClassifier(nn.Module):
    """Simple CNN for real vs synthetic classification."""
    
    def __init__(self, image_size: int = 128):
        super().__init__()
        
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, 3, stride=2, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            
            nn.Conv2d(32, 64, 3, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            
            nn.Conv2d(64, 128, 3, stride=2, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            
            nn.AdaptiveAvgPool2d(1),
        )
        
        self.classifier = nn.Sequential(
            nn.Linear(128, 64),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(64, 2),  # real=0, synthetic=1
        )
    
    def forward(self, x):
        x = self.features(x)
        x = x.flatten(1)
        return self.classifier(x)


def run_realism_test(
    real_images: torch.Tensor,
    synthetic_images: torch.Tensor,
    epochs: int = 10,
    batch_size: int = 16,
    device: torch.device = torch.device("cpu"),
    seed: int = 0,
) -> dict:
    """
    Train and evaluate a realism classifier.
    
    Args:
        real_images: (N, 3, H, W) real images in [0, 1]
        synthetic_images: (M, 3, H, W) synthetic images in [0, 1]
        epochs: training epochs
        device: compute device
    
    Returns:
        dict with accuracy, precision, recall, f1 and interpretation
    """
    # Create labels
    n_real = len(real_images)
    n_synth = len(synthetic_images)
    
    images = torch.cat([real_images, synthetic_images], dim=0)
    labels = torch.cat([
        torch.zeros(n_real, dtype=torch.long),
        torch.ones(n_synth, dtype=torch.long),
    ])
    
    # Train/test split (80/20), seeded so results are reproducible
    torch.manual_seed(seed)
    n = len(images)
    perm = torch.randperm(n)
    split = int(n * 0.8)
    
    train_imgs = images[perm[:split]]
    train_labels = labels[perm[:split]]
    test_imgs = images[perm[split:]]
    test_labels = labels[perm[split:]]
    
    # Train
    model = RealismClassifier(images.shape[2]).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    
    train_dataset = TensorDataset(train_imgs, train_labels)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, drop_last=True)
    
    model.train()
    for epoch in range(epochs):
        for batch_imgs, batch_labels in train_loader:
            batch_imgs = batch_imgs.to(device)
            batch_labels = batch_labels.to(device)
            
            logits = model(batch_imgs)
            loss = F.cross_entropy(logits, batch_labels)
            
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    
    # Evaluate
    model.eval()
    with torch.no_grad():
        test_logits = model(test_imgs.to(device))
        test_preds = test_logits.argmax(dim=1).cpu().numpy()
    
    test_true = test_labels.numpy()
    
    accuracy = float(accuracy_score(test_true, test_preds))
    
    result = {
        "accuracy": accuracy,
        "precision": float(precision_score(test_true, test_preds, average="binary", zero_division=0)),
        "recall": float(recall_score(test_true, test_preds, average="binary", zero_division=0)),
        "f1": float(f1_score(test_true, test_preds, average="binary", zero_division=0)),
        "n_real": n_real,
        "n_synthetic": n_synth,
        "interpretation": _interpret_realism(accuracy),
        "disclaimer": (
            "This is an auxiliary diagnostic test. High accuracy indicates "
            "synthetic images are easily distinguishable from real images. "
            "~50% accuracy suggests they are difficult to distinguish. "
            "This test is not proof of medical validity."
        ),
    }
    
    return result


def _interpret_realism(accuracy: float) -> str:
    """Interpret realism test accuracy."""
    if accuracy < 0.55:
        return "Excellent — synthetic images are nearly indistinguishable from real images."
    elif accuracy < 0.65:
        return "Good — synthetic images are mostly realistic with subtle distinguishing features."
    elif accuracy < 0.75:
        return "Moderate — synthetic images have noticeable differences from real images."
    elif accuracy < 0.85:
        return "Fair — synthetic images show clear differences from real images."
    else:
        return "Poor — synthetic images are easily distinguished from real images."
