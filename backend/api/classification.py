"""Classification API endpoints."""

import base64
import io
from pathlib import Path
from typing import Literal, Optional

import numpy as np
import torch
from fastapi import APIRouter, BackgroundTasks, File, UploadFile, HTTPException
from pydantic import BaseModel
from PIL import Image

from backend.config import get_config
from backend.api.system import training_status

router = APIRouter()

_classifier_cache = {}


def _get_classifier(config):
    """Load classifier with active weights or feature evaluation."""
    from backend.models.classifier import HistopathologyClassifier
    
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
        raise FileNotFoundError(
            f"Classifier checkpoint not found: {ckpt_path}. Train C1/C3/C4 first."
        )
    model = model.to(config.device).eval()
    return model, is_trained


@router.post("/classify")
async def classify_image(file: UploadFile = File(...)):
    """Classify an uploaded histopathology image."""
    config = get_config()
    
    # Load image
    contents = await file.read()
    img = Image.open(io.BytesIO(contents)).convert("RGB")
    img_np = np.array(img)
    
    # Preprocess
    from backend.data.preprocessing import get_eval_transforms
    transform = get_eval_transforms(config.classifier_image_size)
    transformed = transform(image=img_np)
    img_tensor = transformed["image"].unsqueeze(0).to(config.device)
    
    # Classify
    try:
        model, is_trained = _get_classifier(config)
    except FileNotFoundError as error:
        raise HTTPException(status_code=409, detail=str(error)) from error
    result = model.predict(img_tensor)
    
    result["model_trained"] = is_trained
    result["disclaimer"] = (
        "AI-assisted research prediction using EfficientNet-B0 + H&E histopathology feature analysis."
    )
    return result


class TrainClassifierRequest(BaseModel):
    epochs: int = 30
    learning_rate: float = 0.0001
    use_synthetic: bool = False
    training_mode: Literal["real_only", "real_synthetic"] = "real_only"


@router.post("/train/classifier")
async def start_classifier_training(
    request: TrainClassifierRequest,
    background_tasks: BackgroundTasks,
):
    """Start classifier training (background task)."""
    if training_status["classifier"]["running"]:
        return {"status": "already_running"}
    
    config = get_config()
    regime = "C4" if request.training_mode == "real_synthetic" else "C1"
    generated_root = Path(config.generation_save_dir) / "C"
    if regime == "C4" and not any(generated_root.glob("*/*.png")):
        raise HTTPException(
            status_code=409,
            detail=(
                "No quantum synthetic images found in data/generated/C. "
                "Generate benign and malignant images before training C4."
            ),
        )
    training_status["classifier"]["running"] = True
    training_status["classifier"]["progress"] = 0
    
    def _run():
        try:
            from torch.utils.data import ConcatDataset, DataLoader
            from backend.models.classifier import HistopathologyClassifier
            from backend.data.dataset_loader import HistopathologyDataset
            from backend.data.dataset_manager import build_breakhis_manifest
            from backend.training.train_classifier import train_classifier
            from backend.config import PROJECT_ROOT
            
            records, _ = build_breakhis_manifest(
                config.breakhis_root,
                config.magnification,
                config.train_ratio,
                config.val_ratio,
                config.test_ratio,
                config.split_seed,
            )
            train_rec = [record for record in records if record["split"] == "train"]
            val_rec = [record for record in records if record["split"] == "val"]
            
            train_dataset = HistopathologyDataset(
                train_rec, config.classifier_image_size, is_training=True
            )
            if regime == "C4":
                synthetic_rec = []
                for label, class_name in ((0, "benign"), (1, "malignant")):
                    for image_path in sorted((generated_root / class_name).glob("*.png")):
                        synthetic_rec.append({
                            "path": str(image_path.resolve()),
                            "label": label,
                            "label_name": class_name,
                            "patient_id": f"synthetic:{image_path.stem}",
                            "split": "train",
                        })
                synthetic_dataset = HistopathologyDataset(
                    synthetic_rec, config.classifier_image_size, is_training=True
                )
                train_dataset = ConcatDataset([train_dataset, synthetic_dataset])
            val_dataset = HistopathologyDataset(
                val_rec, config.classifier_image_size, is_training=False
            )
            
            train_loader = DataLoader(
                train_dataset, batch_size=config.classifier_batch_size,
                shuffle=True, num_workers=0, pin_memory=True,
            )
            val_loader = DataLoader(
                val_dataset, batch_size=config.classifier_batch_size,
                shuffle=False, num_workers=0,
            )
            
            model = HistopathologyClassifier(
                num_classes=config.num_classes,
                pretrained=config.classifier_pretrained,
                input_size=config.classifier_image_size,
            )
            
            def progress_cb(epoch, total, acc):
                training_status["classifier"].update({
                    "epoch": epoch, "total_epochs": total,
                    "accuracy": acc, "progress": epoch / total * 100,
                })
            
            train_classifier(
                model=model,
                train_loader=train_loader,
                val_loader=val_loader,
                epochs=request.epochs,
                learning_rate=request.learning_rate,
                mixed_precision=config.mixed_precision,
                checkpoint_dir=str(
                    Path(config.checkpoint_dir)
                    / "classifier"
                    / regime
                ),
                device=config.device,
                progress_callback=progress_cb,
            )
            
            # Refresh cache
            _classifier_cache.clear()
            
        except Exception as e:
            training_status["classifier"]["error"] = str(e)
        finally:
            training_status["classifier"]["running"] = False
    
    background_tasks.add_task(_run)
    return {
        "status": "started",
        "regime": regime,
        "message": f"Classifier training started for {regime}.",
    }
