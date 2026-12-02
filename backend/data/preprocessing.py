"""
Image preprocessing pipeline for histopathology images.

Operations:
- Image loading and RGB conversion
- Resize to configurable size
- Normalization (ImageNet or dataset-specific)
- Optional Macenko stain normalization
- Data augmentation (training only)
- Tensor conversion

Uses Albumentations for augmentation pipeline.
"""

from typing import Optional

import cv2
import numpy as np
import torch
import albumentations as A
from albumentations.pytorch import ToTensorV2

# ImageNet normalization statistics
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def get_train_transforms(
    image_size: int = 128,
    aug_config: Optional[dict] = None,
) -> A.Compose:
    """
    Build training augmentation pipeline.
    
    Augmentations applied ONLY during training, never on validation/test.
    """
    if aug_config is None:
        aug_config = {}
    
    transforms = []
    
    # Resize
    transforms.append(A.Resize(image_size, image_size))
    
    # Geometric augmentations
    if aug_config.get("horizontal_flip", True):
        transforms.append(A.HorizontalFlip(p=0.5))
    
    if aug_config.get("vertical_flip", True):
        transforms.append(A.VerticalFlip(p=0.5))
    
    if aug_config.get("rotation_limit", 45) > 0:
        transforms.append(A.Rotate(
            limit=aug_config.get("rotation_limit", 45), p=0.5,
            border_mode=cv2.BORDER_REFLECT_101,
        ))
    
    if aug_config.get("random_crop", True):
        # RandomResizedCrop for scale variation
        crop_kwargs = {
            "scale": (0.8, 1.0),
            "ratio": (0.9, 1.1),
            "p": 0.3,
        }
        # Albumentations 1.x takes separate height/width; 2.x takes size.
        # Supporting both keeps the dashboard functional in existing local
        # environments while requirements pin the newer API for clean installs.
        try:
            transforms.append(A.RandomResizedCrop(
                size=(image_size, image_size), **crop_kwargs
            ))
        except TypeError:
            transforms.append(A.RandomResizedCrop(
                height=image_size, width=image_size, **crop_kwargs
            ))
    
    # Color augmentations (subtle for histopathology)
    if aug_config.get("brightness_contrast", True):
        transforms.append(A.RandomBrightnessContrast(
            brightness_limit=aug_config.get("brightness_limit", 0.1),
            contrast_limit=aug_config.get("contrast_limit", 0.1),
            p=0.3,
        ))
    
    # Normalize and convert to tensor
    transforms.append(A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD))
    transforms.append(ToTensorV2())
    
    return A.Compose(transforms)


def get_eval_transforms(image_size: int = 128) -> A.Compose:
    """
    Build evaluation/inference transform pipeline.
    
    No augmentation — only resize, normalize, and tensor conversion.
    """
    return A.Compose([
        A.Resize(image_size, image_size),
        A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ToTensorV2(),
    ])


def get_generation_transforms(image_size: int = 128) -> A.Compose:
    """
    Transforms for images used in generative model training.
    
    Minimal augmentation to preserve natural distribution.
    """
    return A.Compose([
        A.Resize(image_size, image_size),
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.5),
        A.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),  # [-1, 1] range
        ToTensorV2(),
    ])


def get_raw_transforms(image_size: int = 128) -> A.Compose:
    """
    Minimal transforms — resize and normalize to [-1, 1].
    Used for generative model output comparison.
    """
    return A.Compose([
        A.Resize(image_size, image_size),
        A.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
        ToTensorV2(),
    ])


def denormalize_imagenet(tensor: torch.Tensor) -> torch.Tensor:
    """Reverse ImageNet normalization for visualization."""
    mean = torch.tensor(IMAGENET_MEAN).view(3, 1, 1).to(tensor.device)
    std = torch.tensor(IMAGENET_STD).view(3, 1, 1).to(tensor.device)
    return tensor * std + mean


def denormalize_minusone_one(tensor: torch.Tensor) -> torch.Tensor:
    """Reverse [-1, 1] normalization to [0, 1] for visualization."""
    return (tensor + 1.0) / 2.0


def tensor_to_numpy_image(tensor: torch.Tensor, denorm: str = "imagenet") -> np.ndarray:
    """
    Convert a PyTorch image tensor to numpy array for display.
    
    Args:
        tensor: (C, H, W) tensor
        denorm: "imagenet" or "minusone" normalization to reverse
    
    Returns:
        (H, W, C) numpy array in [0, 255] uint8
    """
    if denorm == "imagenet":
        tensor = denormalize_imagenet(tensor)
    elif denorm == "minusone":
        tensor = denormalize_minusone_one(tensor)
    
    img = tensor.detach().cpu().clamp(0, 1).permute(1, 2, 0).numpy()
    return (img * 255).astype(np.uint8)


# --- Stain Normalization (Optional) ---

class MacenkoNormalizer:
    """
    Macenko stain normalization for H&E histopathology images.
    
    Reference: Macenko et al., "A method for normalizing histology slides
    for quantitative analysis", IEEE ISBI 2009.
    
    This is computationally expensive. Use only when enabled in config.
    """

    def __init__(self):
        # Target stain matrix (typical H&E reference)
        self.target_stain_matrix = np.array([
            [0.5626, 0.2159],
            [0.7201, 0.8012],
            [0.4062, 0.5581],
        ])
        self.target_concentrations = None
        self._fitted = False
    
    def fit(self, target_image: np.ndarray) -> None:
        """Fit normalizer to a reference/target image."""
        stain_matrix, concentrations = self._extract_stain_matrix(target_image)
        self.target_stain_matrix = stain_matrix
        self.target_concentrations = concentrations
        self._fitted = True
    
    def transform(self, image: np.ndarray) -> np.ndarray:
        """Normalize image to match target stain profile."""
        try:
            stain_matrix, concentrations = self._extract_stain_matrix(image)
            
            # Normalize concentrations to target range
            if self.target_concentrations is not None:
                max_conc = np.percentile(concentrations, 99, axis=0)
                target_max = np.percentile(self.target_concentrations, 99, axis=0)
                
                max_conc[max_conc == 0] = 1  # Avoid division by zero
                concentrations = concentrations * (target_max / max_conc)
            
            # Reconstruct image
            od = concentrations @ self.target_stain_matrix.T
            normalized = np.exp(-od).reshape(image.shape)
            normalized = np.clip(normalized * 255, 0, 255).astype(np.uint8)
            
            return normalized
        except Exception:
            # Return original if normalization fails
            return image
    
    def _extract_stain_matrix(self, image: np.ndarray):
        """Extract stain matrix using SVD on optical density."""
        img = image.reshape(-1, 3).astype(np.float64) / 255.0
        img = np.clip(img, 1e-6, 1.0)
        od = -np.log(img)
        
        # Remove background
        od_threshold = 0.15
        mask = np.any(od > od_threshold, axis=1)
        od_filtered = od[mask]
        
        if len(od_filtered) < 10:
            return self.target_stain_matrix, od_filtered
        
        # SVD
        _, _, Vt = np.linalg.svd(od_filtered, full_matrices=False)
        plane = Vt[:2, :]
        
        # Project and find extreme angles
        proj = od_filtered @ plane.T
        angles = np.arctan2(proj[:, 1], proj[:, 0])
        
        min_angle = np.percentile(angles, 1)
        max_angle = np.percentile(angles, 99)
        
        v1 = np.array([np.cos(min_angle), np.sin(min_angle)]) @ plane
        v2 = np.array([np.cos(max_angle), np.sin(max_angle)]) @ plane
        
        # Ensure H is first (higher red channel OD)
        if v1[0] < v2[0]:
            stain_matrix = np.array([v1, v2]).T
        else:
            stain_matrix = np.array([v2, v1]).T
        
        concentrations = od_filtered @ np.linalg.pinv(stain_matrix.T)
        
        return stain_matrix, concentrations


def preprocessing_preview(
    image_path: str,
    image_size: int = 128,
    augmentation_config: Optional[dict] = None,
) -> dict:
    """
    Generate a preprocessing preview showing original and transformed images.
    
    Returns dict with 'original', 'resized', 'augmented' numpy arrays.
    """
    img = cv2.imread(image_path)
    if img is None:
        raise ValueError(f"Cannot load image: {image_path}")
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    
    original = img.copy()
    
    # Resized
    resized = cv2.resize(img, (image_size, image_size))
    
    # Augmented
    train_tf = get_train_transforms(image_size, augmentation_config)
    augmented = train_tf(image=img)["image"]
    augmented_np = tensor_to_numpy_image(augmented, denorm="imagenet")
    
    return {
        "original": original,
        "resized": resized,
        "augmented": augmented_np,
    }
