"""Dataset management API endpoints."""

import base64
import io
from pathlib import Path
from typing import Optional

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from backend.config import get_config, PROJECT_ROOT
from backend.data.dataset_loader import (
    scan_breakhis, scan_bach, patient_level_split, random_split,
    compute_dataset_statistics, save_split_info,
)
from backend.data.demo_dataset import create_demo_dataset, is_demo_mode

router = APIRouter()


class DatasetAnalyzeRequest(BaseModel):
    dataset_name: str = "breakhis"
    dataset_path: Optional[str] = None
    magnification: str = "200X"


@router.get("/datasets")
async def list_datasets():
    """List available datasets and their status."""
    config = get_config()
    
    breakhis_available = not is_demo_mode(config.breakhis_root)
    bach_available = Path(config.bach_root).exists()
    
    return {
        "datasets": [
            {
                "name": "breakhis",
                "display_name": "BreakHis",
                "description": "Breast Cancer Histopathological Image Classification",
                "classes": ["Benign", "Malignant"],
                "available": breakhis_available,
                "path": config.breakhis_root,
                "primary": True,
            },
            {
                "name": "bach",
                "display_name": "BACH",
                "description": "BreAst Cancer Histology (external generalization)",
                "classes": ["Normal", "Benign", "In Situ", "Invasive"],
                "available": bach_available,
                "path": config.bach_root,
                "primary": False,
            },
        ],
        "demo_mode": not breakhis_available,
    }


@router.post("/dataset/analyze")
async def analyze_dataset(request: DatasetAnalyzeRequest):
    """Analyze a dataset and return statistics."""
    config = get_config()
    
    dataset_path = request.dataset_path
    
    if request.dataset_name == "breakhis":
        if dataset_path:
            root = dataset_path
        else:
            root = config.breakhis_root
        
        # Check if demo mode
        if is_demo_mode(root):
            # Create demo dataset
            demo_dir = str(PROJECT_ROOT / "data" / "demo")
            records = create_demo_dataset(demo_dir, num_per_class=20, image_size=config.image_size)
            train_rec, val_rec, test_rec = patient_level_split(
                records, config.train_ratio, config.val_ratio, config.test_ratio, config.split_seed
            )
            is_demo = True
        else:
            records = scan_breakhis(root, request.magnification)
            if not records:
                raise HTTPException(404, f"No images found in {root}")
            train_rec, val_rec, test_rec = patient_level_split(
                records, config.train_ratio, config.val_ratio, config.test_ratio, config.split_seed
            )
            is_demo = False
    
    elif request.dataset_name == "bach":
        root = dataset_path or config.bach_root
        records = scan_bach(root)
        if not records:
            raise HTTPException(404, f"No images found in {root}")
        train_rec, val_rec, test_rec = random_split(
            records, config.train_ratio, config.val_ratio, config.test_ratio, config.split_seed
        )
        is_demo = False
    else:
        raise HTTPException(400, f"Unknown dataset: {request.dataset_name}")
    
    # Save split info
    split_dir = str(PROJECT_ROOT / "data" / "splits")
    save_split_info(split_dir, train_rec, val_rec, test_rec, {
        "dataset": request.dataset_name,
        "magnification": request.magnification,
        "split_seed": config.split_seed,
    })
    
    # Get sample images (encode as base64 for API)
    from backend.data.dataset_loader import HistopathologyDataset
    import numpy as np
    
    sample_dataset = HistopathologyDataset(train_rec[:8], config.image_size, is_training=False)
    samples = sample_dataset.get_sample_images(8)
    
    sample_images = []
    for s in samples:
        from backend.data.preprocessing import tensor_to_numpy_image
        img_np = tensor_to_numpy_image(s["image"], denorm="imagenet")
        from PIL import Image
        pil_img = Image.fromarray(img_np)
        buffer = io.BytesIO()
        pil_img.save(buffer, format="PNG")
        img_b64 = base64.b64encode(buffer.getvalue()).decode()
        sample_images.append({
            "image": f"data:image/png;base64,{img_b64}",
            "label": s["label_name"],
        })
    
    return {
        "dataset": request.dataset_name,
        "is_demo": is_demo,
        "total_statistics": compute_dataset_statistics(records),
        "train": compute_dataset_statistics(train_rec),
        "val": compute_dataset_statistics(val_rec),
        "test": compute_dataset_statistics(test_rec),
        "sample_images": sample_images,
        "warning": "Demo mode — using placeholder images, not real data." if is_demo else None,
    }
