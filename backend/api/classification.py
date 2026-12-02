"""Classification API: inference on uploads / real samples / synthetic images, and
C1 / C3 / C4 classifier training jobs (real-only vs real + synthetic)."""

from __future__ import annotations

import io
import json
from datetime import datetime
from pathlib import Path
from typing import Literal, Optional

import numpy as np
import torch
from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from PIL import Image
from pydantic import BaseModel

from backend.api import registry
from backend.api.jobs import JobCancelled, job_manager
from backend.config import PROJECT_ROOT, get_config

router = APIRouter()

DISCLAIMER = (
    "Research prediction from a learned EfficientNet-B0 classifier. Not a medical device; "
    "never use for patient care."
)


# --- Image helpers --------------------------------------------------------

def load_upload(contents: bytes) -> np.ndarray:
    try:
        return np.array(Image.open(io.BytesIO(contents)).convert("RGB"))
    except Exception as error:  # noqa: BLE001
        raise HTTPException(422, f"Could not read the uploaded file as an image: {error}") from error


def resolve_image_path(path: str) -> Path:
    """Resolve a project image path, allowing only generated images and dataset files."""
    config = get_config()
    candidate = Path(path)
    if not candidate.is_absolute():
        candidate = PROJECT_ROOT / candidate
    candidate = candidate.resolve()
    allowed_roots = [
        Path(config.generation_save_dir).resolve(),
        Path(config.breakhis_root).resolve(),
    ]
    if not any(candidate.is_relative_to(root) for root in allowed_roots):
        raise HTTPException(403, "Only generated images and BreakHis dataset images can be referenced.")
    if not candidate.is_file():
        raise HTTPException(404, f"Image not found: {path}")
    return candidate


def load_path(path: str) -> np.ndarray:
    return np.array(Image.open(resolve_image_path(path)).convert("RGB"))


def to_tensor(img_np: np.ndarray) -> torch.Tensor:
    from backend.data.preprocessing import get_eval_transforms

    config = get_config()
    transform = get_eval_transforms(config.classifier_image_size)
    return transform(image=img_np)["image"].unsqueeze(0).to(config.device)


def predict(img_np: np.ndarray, regime: Optional[str]) -> dict:
    try:
        regime = registry.resolve_regime(regime)
        model = registry.get_classifier(regime)
    except (FileNotFoundError, ValueError) as error:
        raise HTTPException(409, str(error)) from error
    result = model.predict(to_tensor(img_np))
    result["regime"] = regime
    result["regime_name"] = registry.CLASSIFIER_REGIMES[regime]["name"]
    result["model_trained"] = True
    result["disclaimer"] = DISCLAIMER
    return result


def _expected_label(path: Optional[str]) -> Optional[str]:
    if not path:
        return None
    lowered = Path(path).as_posix().lower()
    if "/benign/" in lowered:
        return "Benign"
    if "/malignant/" in lowered:
        return "Malignant"
    return None


# --- Inference endpoints -------------------------------------------------

@router.get("/classifier/regimes")
def classifier_regimes():
    """Training state and stored validation/test metrics of every classifier regime."""
    config = get_config()
    regimes = []
    for regime, info in registry.CLASSIFIER_REGIMES.items():
        meta = registry.checkpoint_meta(registry.classifier_checkpoint(regime))
        metrics_path = Path(config.results_dir) / "classifier_runs" / regime / "metrics.json"
        metrics = None
        if metrics_path.is_file():
            with metrics_path.open("r", encoding="utf-8") as handle:
                payload = json.load(handle)
            metrics = {
                "validation": payload.get("validation_metrics"),
                "test": payload.get("test_metrics"),
                "real_training_images": payload.get("real_training_images"),
                "synthetic_training_images": payload.get("synthetic_training_images"),
                "combined_training_images": payload.get("combined_training_images"),
                "completed_at": payload.get("completed_at"),
                "history": payload.get("history"),
            }
        synthetic = info["synthetic_ablation"]
        synthetic_counts = None
        if synthetic:
            root = registry.generated_root() / synthetic
            synthetic_counts = {
                name: len(list((root / name).glob("*.png"))) for name in registry.CLASS_NAMES
            }
        regimes.append({
            "id": regime,
            "name": info["name"],
            "synthetic_ablation": synthetic,
            "synthetic_counts": synthetic_counts,
            "trained": meta["ready"],
            "checkpoint": meta,
            "metrics": metrics,
            "active": regime == config.classifier_active_regime,
        })
    return {"regimes": regimes, "active_regime": config.classifier_active_regime}


@router.post("/classify")
def classify_image(file: UploadFile = File(...), regime: Optional[str] = Form(None)):
    """Classify an uploaded histopathology image."""
    img_np = load_upload(file.file.read())
    return predict(img_np, regime or None)


class ClassifyPathRequest(BaseModel):
    path: str
    regime: Optional[str] = None


@router.post("/classify/path")
def classify_path(request: ClassifyPathRequest):
    """Classify a synthetic image from data/generated or a BreakHis dataset image."""
    result = predict(load_path(request.path), request.regime)
    result["path"] = request.path
    result["expected_label"] = _expected_label(request.path)
    return result


@router.post("/classify/compare")
def classify_compare(
    file: Optional[UploadFile] = File(None), path: Optional[str] = Form(None)
):
    """Run every trained classifier regime on the same image (C1 vs C3 vs C4)."""
    if file is None and not path:
        raise HTTPException(422, "Upload a file or provide an image path.")
    img_np = load_upload(file.file.read()) if file is not None else load_path(path)
    results = []
    for regime in registry.available_classifier_regimes():
        results.append(predict(img_np, regime))
    if not results:
        raise HTTPException(409, "No trained classifier regimes yet. Train C1 first.")
    return {"results": results, "expected_label": _expected_label(path)}


class BatchClassifyRequest(BaseModel):
    ablation: str = "C"
    regime: Optional[str] = None
    limit: int = 64


@router.post("/classify/generated-batch")
def classify_generated_batch(request: BatchClassifyRequest):
    """Classify saved synthetic images and report how often the classifier agrees
    with the class they were generated for (a label-consistency check)."""
    root = registry.generated_root() / request.ablation
    paths: list[tuple[Path, str]] = []
    for class_name in registry.CLASS_NAMES:
        files = sorted((root / class_name).glob("*.png"), reverse=True)[: max(1, request.limit // 2)]
        paths.extend((path, class_name) for path in files)
    if not paths:
        raise HTTPException(404, f"No synthetic images saved for ablation {request.ablation}.")
    try:
        regime = registry.resolve_regime(request.regime)
        model = registry.get_classifier(regime)
    except (FileNotFoundError, ValueError) as error:
        raise HTTPException(409, str(error)) from error
    rows = []
    per_class = {name: {"total": 0, "agree": 0} for name in registry.CLASS_NAMES}
    for path, class_name in paths:
        result = model.predict(to_tensor(np.array(Image.open(path).convert("RGB"))))
        agree = result["class_name"].lower() == class_name
        per_class[class_name]["total"] += 1
        per_class[class_name]["agree"] += int(agree)
        rows.append({
            "path": registry.to_project_relative(path),
            "url": "/static/generated/" + path.relative_to(registry.generated_root()).as_posix(),
            "generated_as": class_name,
            "predicted": result["class_name"],
            "confidence": result["confidence"],
            "probabilities": result["probabilities"],
            "agree": agree,
        })
    total = sum(v["total"] for v in per_class.values())
    agree_total = sum(v["agree"] for v in per_class.values())
    return {
        "ablation": request.ablation,
        "regime": regime,
        "rows": rows,
        "per_class": per_class,
        "agreement": agree_total / total if total else None,
        "note": (
            "Agreement measures whether the classifier recognises synthetic images as the class "
            "they were conditioned on. It is a sanity check, not evidence of realism."
        ),
    }


# --- Training ------------------------------------------------------------

class TrainClassifierRequest(BaseModel):
    regime: Literal["C1", "C3", "C4"] = "C1"
    epochs: int = 5
    learning_rate: Optional[float] = None
    max_synthetic_per_class: Optional[int] = None
    evaluate_test: bool = True
    # Experimental variants (saved under results/classifier_runs/<variant>):
    variant: Optional[str] = None
    synthetic_dirs: Optional[list[str]] = None  # folders under data/generated
    synthetic_classes: Optional[list[Literal["benign", "malignant"]]] = None
    min_teacher_confidence: Optional[float] = None  # keep images C1 confidently labels as intended
    balance_classes: bool = False  # add synthetic images only up to class balance
    variant_label: Optional[str] = None
    seed: Optional[int] = None  # training seed (default: config seed)
    # Legacy field from the previous UI.
    training_mode: Optional[Literal["real_only", "real_synthetic"]] = None


def synthetic_records(root: Path, limit_per_class: Optional[int] = None) -> list[dict]:
    records = []
    for label, class_name in enumerate(registry.CLASS_NAMES):
        files = sorted((root / class_name).glob("*.png"))
        if limit_per_class:
            files = files[-limit_per_class:]
        for path in files:
            records.append({
                "path": str(path.resolve()),
                "label": label,
                "label_name": class_name,
                "patient_id": f"synthetic:{path.stem}",
                "magnification": "synthetic",
                "subtype": "synthetic",
                "split": "train",
            })
    return records


def _train_classifier_job(job, request: TrainClassifierRequest) -> dict:
    from torch.utils.data import ConcatDataset, DataLoader

    from backend.data.dataset_loader import HistopathologyDataset
    from backend.data.dataset_manager import assert_train_only, load_manifest
    from backend.models.classifier import HistopathologyClassifier
    from backend.training.train_classifier import evaluate_classifier, train_classifier
    from backend.utils.logging_utils import ExperimentLogger
    from backend.utils.seed import set_seed

    config = get_config()
    set_seed(request.seed if request.seed is not None else config.random_seed)
    regime = request.regime
    info = registry.CLASSIFIER_REGIMES[regime]
    job.update(2, f"Loading patient-level manifest for regime {regime} ({info['name']})")
    train_records = load_manifest(config.manifest_path, "train")
    val_records = load_manifest(config.manifest_path, "val")
    assert_train_only(train_records)

    from backend.data.preprocessing import get_eval_transforms, get_train_transforms
    from backend.data.tensor_cache import CachedImageDataset, build_classifier_cache

    size = config.classifier_image_size
    cache_dir = Path(config.manifest_path).parent
    aug = {
        "horizontal_flip": config.aug_horizontal_flip, "vertical_flip": config.aug_vertical_flip,
        "rotation_limit": config.aug_rotation_limit, "random_crop": config.aug_random_crop,
        "brightness_contrast": config.aug_brightness_contrast,
        "brightness_limit": config.aug_brightness_limit, "contrast_limit": config.aug_contrast_limit,
    }
    train_tf = get_train_transforms(size, aug) if config.augmentation_enabled else get_eval_transforms(size)
    job.update(3, "Caching real train/validation images at 224 px (first run only)")
    train_cache = build_classifier_cache(
        train_records, size, cache_dir,
        progress=lambda i, n: job.update(None, f"Caching train images {i}/{n}"),
    )
    val_cache = build_classifier_cache(
        val_records, size, cache_dir,
        progress=lambda i, n: job.update(None, f"Caching validation images {i}/{n}"),
    )
    datasets = [CachedImageDataset(train_records, train_cache, train_tf)]
    synthetic_count = 0
    synthetic_by_class = {}
    synthetic_report = {}
    if info["synthetic_ablation"] or request.synthetic_dirs:
        dirs = request.synthetic_dirs or [info["synthetic_ablation"]]
        generated = []
        for name in dirs:
            generated += synthetic_records(registry.generated_root() / name, request.max_synthetic_per_class)
        if request.synthetic_classes:
            generated = [r for r in generated if r["label_name"] in request.synthetic_classes]
        synthetic_report["candidates"] = len(generated)
        if request.min_teacher_confidence is not None:
            job.update(4, f"Filtering {len(generated)} synthetic images with the real-data teacher C1 "
                          f"(keep confidence >= {request.min_teacher_confidence:.2f} for the intended class)")
            teacher = registry.get_classifier("C1")
            kept = []
            with torch.no_grad():
                for start in range(0, len(generated), 64):
                    chunk = generated[start:start + 64]
                    batch = torch.cat([to_tensor(np.array(Image.open(r["path"]).convert("RGB"))) for r in chunk])
                    probs = torch.softmax(teacher(batch), dim=1).cpu()
                    kept += [r for r, pr in zip(chunk, probs) if float(pr[r["label"]]) >= request.min_teacher_confidence]
            generated = kept
            synthetic_report["kept_after_filter"] = len(generated)
        if request.balance_classes:
            real_counts = {name: sum(1 for r in train_records if r["label_name"] == name) for name in registry.CLASS_NAMES}
            target = max(real_counts.values())
            balanced = []
            for name in registry.CLASS_NAMES:
                pool = [r for r in generated if r["label_name"] == name]
                balanced += pool[: max(0, target - real_counts[name])]
            generated = balanced
            synthetic_report["real_counts"] = real_counts
        synthetic_by_class = {
            name: sum(1 for r in generated if r["label_name"] == name)
            for name in registry.CLASS_NAMES
        }
        needs_both = not (request.synthetic_classes or request.balance_classes)
        if not generated or (needs_both and not all(synthetic_by_class.values())):
            raise FileNotFoundError(
                f"Regime {regime} needs synthetic images ({', '.join(dirs)}). Generate a synthetic dataset first."
            )
        assert_train_only(generated)
        synthetic_count = len(generated)
        dataset = HistopathologyDataset(generated, size, is_training=True,
                                        augmentation_enabled=config.augmentation_enabled)
        dataset.transform = train_tf
        datasets.append(dataset)
        job.log(f"Added {synthetic_count} synthetic images: {synthetic_by_class}")

    train_dataset = datasets[0] if len(datasets) == 1 else ConcatDataset(datasets)
    pin = config.device.type == "cuda"
    train_loader = DataLoader(train_dataset, batch_size=config.classifier_batch_size,
                              shuffle=True, num_workers=0, pin_memory=pin)
    val_loader = DataLoader(
        CachedImageDataset(val_records, val_cache, get_eval_transforms(size)),
        batch_size=config.classifier_batch_size * 2, shuffle=False, num_workers=0,
    )

    model = HistopathologyClassifier(
        config.num_classes, config.classifier_pretrained, input_size=config.classifier_image_size,
    )
    run_name = request.variant or regime
    checkpoint_dir = Path(config.checkpoint_dir) / "classifier" / run_name
    result_dir = Path(config.results_dir) / "classifier_runs" / run_name
    result_dir.mkdir(parents=True, exist_ok=True)
    logger = ExperimentLogger(config.log_dir, f"classifier_{run_name}")
    logger.log_config(config.to_dict() | {
        "classifier_regime": regime,
        "synthetic_ablation": info["synthetic_ablation"],
        "real_training_images": len(train_records),
        "combined_training_images": len(train_dataset),
    })
    epochs = request.epochs
    # Validation runs at the end of each epoch; reserve ~85% of the bar for training.
    span = 85.0

    def batch_cb(epoch, step, steps, loss):
        job.check_cancelled()
        if step % 10 == 0 or step == steps:
            done = (epoch + step / steps) / epochs
            job.update(5 + span * done, None, train_loss=round(loss, 4))
            job.message = f"Epoch {epoch + 1}/{epochs} · batch {step}/{steps} · loss {loss:.4f}"

    def epoch_cb(epoch, total, accuracy):
        job.update(5 + span * epoch / total, f"Epoch {epoch}/{total} done · val accuracy {accuracy:.4f}",
                   val_accuracy=round(accuracy, 4), epoch=epoch)

    try:
        history = train_classifier(
            model, train_loader, val_loader, epochs,
            request.learning_rate or config.classifier_lr, config.classifier_weight_decay,
            config.classifier_grad_accum, config.mixed_precision, config.early_stopping_patience,
            str(checkpoint_dir), config.device, logger,
            progress_callback=epoch_cb, batch_callback=batch_cb,
        )
    except JobCancelled:
        logger.finish("cancelled")
        raise
    except Exception:
        logger.finish("failed")
        raise

    job.update(91, "Re-loading best checkpoint and measuring validation metrics")
    best = torch.load(checkpoint_dir / "best.pt", map_location=config.device, weights_only=False)
    model.load_state_dict(best["model_state_dict"])
    model = model.to(config.device)
    criterion = torch.nn.CrossEntropyLoss()
    val_metrics = evaluate_classifier(model, val_loader, criterion, config.device, config.mixed_precision)
    test_metrics = None
    if request.evaluate_test:
        job.update(95, "Measuring held-out test-patient metrics")
        test_records = load_manifest(config.manifest_path, "test")
        test_cache = build_classifier_cache(test_records, size, cache_dir)
        test_loader = DataLoader(
            CachedImageDataset(test_records, test_cache, get_eval_transforms(size)),
            batch_size=config.classifier_batch_size * 2, shuffle=False, num_workers=0,
        )
        test_metrics = evaluate_classifier(model, test_loader, criterion, config.device, config.mixed_precision)

    payload = {
        "regime": run_name,
        "base_regime": regime,
        "variant_settings": {
            "synthetic_dirs": request.synthetic_dirs, "synthetic_classes": request.synthetic_classes,
            "min_teacher_confidence": request.min_teacher_confidence, "balance_classes": request.balance_classes,
        } if request.variant else None,
        "synthetic_selection": synthetic_report or None,
        "name": request.variant_label or info["name"],
        "synthetic_ablation": info["synthetic_ablation"],
        "history": history,
        "validation_metrics": val_metrics,
        "test_metrics": test_metrics,
        "checkpoint": registry.to_project_relative(checkpoint_dir / "best.pt"),
        "real_training_images": len(train_records),
        "synthetic_training_images": synthetic_count,
        "synthetic_by_class": synthetic_by_class,
        "combined_training_images": len(train_dataset),
        "epochs_requested": epochs,
        "seed": request.seed if request.seed is not None else config.random_seed,
        "completed_at": datetime.now().isoformat(timespec="seconds"),
    }
    with (result_dir / "metrics.json").open("w", encoding="utf-8", newline="\n") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True, default=float)
        handle.write("\n")
    logger.log_metrics({k: v for k, v in val_metrics.items() if isinstance(v, (int, float))})
    logger.finish("completed")
    return {
        "regime": run_name,
        "synthetic_by_class": synthetic_by_class,
        "validation_metrics": _scalar_metrics(val_metrics),
        "test_metrics": _scalar_metrics(test_metrics) if test_metrics else None,
        "synthetic_training_images": synthetic_count,
    }


def _scalar_metrics(metrics: dict) -> dict:
    return {k: v for k, v in metrics.items() if isinstance(v, (int, float))}


@router.post("/train/classifier")
def start_classifier_training(request: TrainClassifierRequest):
    """Start a C1 / C3 / C4 classifier training job."""
    if request.training_mode == "real_synthetic":
        request.regime = "C4"
    if not 1 <= request.epochs <= 100:
        raise HTTPException(422, "epochs must be between 1 and 100")
    info = registry.CLASSIFIER_REGIMES[request.regime]
    if info["synthetic_ablation"]:
        root = registry.generated_root() / info["synthetic_ablation"]
        missing = [name for name in registry.CLASS_NAMES if not any((root / name).glob("*.png"))]
        if missing:
            raise HTTPException(
                409,
                f"Regime {request.regime} trains on real + synthetic ablation "
                f"{info['synthetic_ablation']} images, but none exist yet for: {', '.join(missing)}. "
                "Generate a synthetic dataset on the Generation page first.",
            )
    if job_manager.active("train_classifier"):
        raise HTTPException(409, "A classifier training job is already running.")
    job = job_manager.submit(
        "train_classifier",
        f"Train classifier {request.regime} · {info['name']}",
        lambda job: _train_classifier_job(job, request),
        params=request.model_dump(),
    )
    return {"status": "started", "job": job.to_dict(), "regime": request.regime}
