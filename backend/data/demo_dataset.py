"""
Demo dataset for when no real dataset is available.

Generates small synthetic placeholder images (colored noise patterns)
clearly marked as DEMO data. Never presented as real BreakHis results.
"""

import numpy as np
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
from typing import Optional


def generate_demo_image(
    image_size: int = 128,
    label: str = "benign",
    seed: Optional[int] = None,
) -> np.ndarray:
    """
    Generate a demo placeholder histopathology-like image.
    
    Uses colored noise patterns that vaguely resemble tissue:
    - Benign: pinkish-purple tones (typical H&E staining)
    - Malignant: darker purple with more variation
    
    These are NOT real histopathology images.
    """
    if seed is not None:
        rng = np.random.RandomState(seed)
    else:
        rng = np.random.RandomState()
    
    img = np.zeros((image_size, image_size, 3), dtype=np.uint8)
    
    if label in ("benign", "Benign", "Normal"):
        # Pinkish background with subtle structure
        base_r, base_g, base_b = 220, 180, 200
        var = 30
    else:
        # Darker purple with more variation (malignant-like)
        base_r, base_g, base_b = 160, 100, 160
        var = 50
    
    # Generate structured noise
    for c, base in enumerate([base_r, base_g, base_b]):
        noise = rng.randint(-var, var + 1, (image_size, image_size))
        # Add some blob-like structures
        for _ in range(rng.randint(5, 15)):
            cx, cy = rng.randint(0, image_size, 2)
            radius = rng.randint(5, 20)
            y, x = np.ogrid[-cy:image_size - cy, -cx:image_size - cx]
            mask = x * x + y * y <= radius * radius
            noise[mask] += rng.randint(-20, 20)
        
        channel = np.clip(base + noise, 0, 255).astype(np.uint8)
        img[:, :, c] = channel
    
    return img


def create_demo_dataset(
    output_dir: str,
    num_per_class: int = 20,
    image_size: int = 128,
    seed: int = 42,
) -> list[dict]:
    """
    Create a small demo dataset with placeholder images.
    
    Returns list of records compatible with dataset_loader format.
    """
    records = []
    output_path = Path(output_dir)
    
    for label_name, label_id in [("benign", 0), ("malignant", 1)]:
        class_dir = output_path / label_name
        class_dir.mkdir(parents=True, exist_ok=True)
        
        for i in range(num_per_class):
            img = generate_demo_image(image_size, label_name, seed=seed + label_id * 1000 + i)
            
            # Add "DEMO" watermark
            pil_img = Image.fromarray(img)
            draw = ImageDraw.Draw(pil_img)
            try:
                draw.text((5, 5), "DEMO", fill=(255, 255, 0))
            except Exception:
                pass
            
            fname = f"demo_{label_name}_{i:04d}.png"
            save_path = class_dir / fname
            pil_img.save(save_path)
            
            records.append({
                "path": str(save_path),
                "label": label_id,
                "label_name": label_name,
                "subtype": "demo",
                "patient_id": f"demo_patient_{i % 5}",  # 5 fake patients
                "magnification": "200X",
                "is_demo": True,
            })
    
    return records


def is_demo_mode(dataset_root: str) -> bool:
    """Check if we should use demo mode (dataset not found)."""
    root = Path(dataset_root)
    if not root.exists():
        return True
    # Check if it has the expected structure
    has_benign = (root / "histology_slides" / "breast" / "benign").exists() or (root / "benign").exists()
    has_malignant = (root / "histology_slides" / "breast" / "malignant").exists() or (root / "malignant").exists()
    return not (has_benign or has_malignant)
