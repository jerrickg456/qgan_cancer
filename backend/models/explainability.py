"""
Grad-CAM explainability for histopathology classification.

Generates visual explanations showing which image regions contributed
most strongly to the model's prediction.

DISCLAIMER: Highlighted regions represent areas that contributed strongly
to the model's prediction. This does NOT prove that a particular region
is cancerous. This is an AI-assisted research tool, not a clinical
diagnostic system.
"""

from typing import Optional

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from backend.models.classifier import HistopathologyClassifier
from backend.data.preprocessing import denormalize_imagenet, tensor_to_numpy_image


class GradCAM:
    """
    Grad-CAM implementation for EfficientNet-B0.
    
    Produces class-discriminative localization maps highlighting
    important regions for the predicted class.
    """
    
    def __init__(self, model: HistopathologyClassifier):
        self.model = model
        self.model.eval()
        
        # Get target layer
        self.target_layer = model.get_grad_cam_target_layer()
        
        # Hooks
        self.gradients = None
        self.activations = None
        
        self._register_hooks()
    
    def _register_hooks(self):
        """Register forward and backward hooks on target layer."""
        def forward_hook(module, input, output):
            self.activations = output.detach()
        
        def backward_hook(module, grad_input, grad_output):
            self.gradients = grad_output[0].detach()
        
        self._handles = [
            self.target_layer.register_forward_hook(forward_hook),
            self.target_layer.register_full_backward_hook(backward_hook),
        ]

    def remove_hooks(self) -> None:
        """Detach hooks so a cached, shared model does not accumulate them."""
        for handle in getattr(self, "_handles", []):
            handle.remove()
        self._handles = []
    
    def generate(
        self,
        image: torch.Tensor,
        target_class: Optional[int] = None,
    ) -> dict:
        """
        Generate Grad-CAM heatmap for an input image.
        
        Args:
            image: (1, 3, H, W) normalized input tensor
            target_class: class index to explain (None = predicted class)
        
        Returns:
            dict with 'heatmap', 'overlay', 'prediction', 'confidence'
        """
        self.model.eval()
        image = image.requires_grad_(True)
        
        # Forward pass
        logits = self.model(image)
        probs = F.softmax(logits, dim=1)
        
        if target_class is None:
            target_class = logits.argmax(dim=1).item()
        
        confidence = probs[0, target_class].item()
        
        # Backward pass for target class
        self.model.zero_grad()
        logits[0, target_class].backward()
        
        # Compute Grad-CAM
        gradients = self.gradients[0]    # (C, H, W)
        activations = self.activations[0]  # (C, H, W)
        
        # Global average pooling of gradients
        weights = gradients.mean(dim=(1, 2))  # (C,)
        
        # Weighted combination of activation maps
        cam = (weights.unsqueeze(-1).unsqueeze(-1) * activations).sum(dim=0)  # (H, W)
        cam = F.relu(cam)  # ReLU to keep only positive contributions
        
        # Normalize
        if cam.max() > 0:
            cam = cam / cam.max()
        
        # Resize to input image size
        cam = cam.unsqueeze(0).unsqueeze(0)  # (1, 1, H, W)
        cam = F.interpolate(
            cam, size=(image.shape[2], image.shape[3]),
            mode="bilinear", align_corners=False,
        )
        cam = cam.squeeze().cpu().numpy()  # (H, W)
        
        # Create heatmap
        heatmap = cv2.applyColorMap(
            (cam * 255).astype(np.uint8), cv2.COLORMAP_JET
        )
        heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)
        
        # Create overlay on original image
        original_np = tensor_to_numpy_image(image[0].detach(), denorm="imagenet")
        overlay = cv2.addWeighted(original_np, 0.6, heatmap, 0.4, 0)
        
        # Class names
        class_names = {0: "Benign", 1: "Malignant"}
        if self.model.num_classes > 2:
            class_names = {0: "Normal", 1: "Benign", 2: "In Situ", 3: "Invasive"}
        
        all_probs = {
            class_names.get(i, f"Class {i}"): probs[0, i].item()
            for i in range(self.model.num_classes)
        }
        
        return {
            "heatmap": heatmap,           # (H, W, 3) uint8
            "overlay": overlay,            # (H, W, 3) uint8
            "original": original_np,       # (H, W, 3) uint8
            "cam_raw": cam,                # (H, W) float [0, 1]
            "prediction": {
                "class": target_class,
                "class_name": class_names.get(target_class, f"Class {target_class}"),
                "confidence": confidence,
                "probabilities": all_probs,
            },
            "disclaimer": (
                "Highlighted regions represent areas that contributed strongly "
                "to the model's prediction. This is an AI-assisted research "
                "prediction, not a clinical diagnosis."
            ),
        }
