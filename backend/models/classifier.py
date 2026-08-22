"""
EfficientNet-B0 classifier for benign/malignant breast histopathology classification.

Supports two training modes:
- Mode A: Real data only (baseline)
- Mode B: Real + synthetic data

Uses pretrained EfficientNet-B0 for transfer learning,
optimized for RTX 3050 4GB VRAM.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models


class HistopathologyClassifier(nn.Module):
    """
    EfficientNet-B0 classifier for histopathology image classification.
    
    Pretrained on ImageNet, fine-tuned on histopathology data.
    Supports binary (benign/malignant) and multi-class classification.
    """
    
    def __init__(
        self,
        num_classes: int = 2,
        pretrained: bool = True,
        dropout: float = 0.3,
        input_size: int = 224,
    ):
        super().__init__()
        
        self.num_classes = num_classes
        self.input_size = input_size
        
        # Load pretrained EfficientNet-B0
        if pretrained:
            weights = models.EfficientNet_B0_Weights.IMAGENET1K_V1
            self.backbone = models.efficientnet_b0(weights=weights)
        else:
            self.backbone = models.efficientnet_b0(weights=None)
        
        # Replace classifier head
        in_features = self.backbone.classifier[1].in_features
        self.backbone.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(in_features, 256),
            nn.SiLU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(256, num_classes),
        )
        
        # Store the last conv layer name for Grad-CAM
        self.target_layer_name = "backbone.features.8"
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.
        
        Args:
            x: (B, 3, H, W) normalized input image
        
        Returns:
            (B, num_classes) logits
        """
        if x.shape[-2:] != (self.input_size, self.input_size):
            x = F.interpolate(
                x, size=(self.input_size, self.input_size), mode="bicubic", align_corners=False
            )
        return self.backbone(x)
    
    def predict(self, x: torch.Tensor) -> dict:
        """
        Predict class with confidence.
        
        Returns dict with 'class', 'class_name', 'confidence', 'probabilities'.
        """
        self.eval()
        with torch.no_grad():
            logits = self.forward(x)
            probs = torch.softmax(logits, dim=1)
            confidence, predicted = probs.max(dim=1)
            predicted_class = int(predicted[0].item())
            conf = float(confidence[0].item())
        
        class_names = {0: "Benign", 1: "Malignant"}
        
        return {
            "class": predicted_class,
            "class_name": class_names.get(predicted_class, f"Class {predicted_class}"),
            "confidence": round(float(conf), 4),
            "probabilities": {
                class_names.get(index, f"Class {index}"): round(float(value), 4)
                for index, value in enumerate(probs[0].cpu().tolist())
            },
        }
    
    def get_grad_cam_target_layer(self):
        """Get the target layer for Grad-CAM visualization."""
        # EfficientNet-B0 last feature block
        return self.backbone.features[-1]
    
    def get_model_info(self) -> dict:
        """Get model information."""
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return {
            "model": "EfficientNet-B0",
            "num_classes": self.num_classes,
            "total_params": total,
            "trainable_params": trainable,
        }
