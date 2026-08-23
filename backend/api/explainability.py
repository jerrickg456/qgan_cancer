"""Explainability API endpoints — Grad-CAM."""

import base64
import io
from typing import Optional

import numpy as np
import torch
from fastapi import APIRouter, File, UploadFile, HTTPException
from PIL import Image

from backend.config import get_config

router = APIRouter()


@router.post("/explain")
async def explain_prediction(file: UploadFile = File(...)):
    """Generate Grad-CAM explanation for an uploaded image."""
    from backend.models.classifier import HistopathologyClassifier
    from backend.models.explainability import GradCAM
    from backend.data.preprocessing import get_eval_transforms
    from pathlib import Path
    
    config = get_config()
    
    # Load image
    contents = await file.read()
    img = Image.open(io.BytesIO(contents)).convert("RGB")
    img_np = np.array(img)
    
    # Preprocess
    transform = get_eval_transforms(config.classifier_image_size)
    transformed = transform(image=img_np)
    img_tensor = transformed["image"].unsqueeze(0).to(config.device)
    
    # Load classifier
    model = HistopathologyClassifier(
        num_classes=config.num_classes,
        pretrained=config.classifier_pretrained,
        input_size=config.classifier_image_size,
    )
    
    ckpt_path = (
        Path(config.checkpoint_dir)
        / "classifier"
        / config.classifier_active_regime
        / "best.pt"
    )
    is_trained = False
    if ckpt_path.exists():
        ckpt = torch.load(ckpt_path, map_location=config.device, weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])
        is_trained = True
    
    if not is_trained:
        raise HTTPException(
            status_code=409,
            detail=f"Classifier checkpoint not found: {ckpt_path}. Train a classifier first.",
        )
    model = model.to(config.device).eval()
    
    # Generate Grad-CAM
    grad_cam = GradCAM(model)
    result = grad_cam.generate(img_tensor)
    
    # Encode images as base64
    response = {
        "prediction": result["prediction"],
        "disclaimer": result["disclaimer"],
        "model_trained": is_trained,
    }
    
    for key in ["original", "heatmap", "overlay"]:
        pil_img = Image.fromarray(result[key])
        buffer = io.BytesIO()
        pil_img.save(buffer, format="PNG")
        response[key] = f"data:image/png;base64,{base64.b64encode(buffer.getvalue()).decode()}"
    
    return response
