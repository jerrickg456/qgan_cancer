"""Dataset API: BreakHis summary, patient-safe split preparation and sample browser."""

from __future__ import annotations

import base64
import io
import json
import random
from pathlib import Path
from typing import Literal, Optional

from fastapi import APIRouter, HTTPException
from PIL import Image
from pydantic import BaseModel

from backend.api import registry
from backend.api.jobs import job_manager
from backend.config import get_config

router = APIRouter()

_manifest_cache: dict = {}


def _manifest() -> list[dict]:
    from backend.data.dataset_manager import load_manifest

    config = get_config()
    path = Path(config.manifest_path)
    try:
        mtime = path.stat().st_mtime
    except OSError as error:
        raise HTTPException(
            404, "Dataset manifest not found. Run dataset preparation from the Dataset page."
        ) from error
    if _manifest_cache.get("mtime") != mtime:
        _manifest_cache["records"] = load_manifest(path)
        _manifest_cache["mtime"] = mtime
    return _manifest_cache["records"]


def _thumb(path: str, size: int = 160) -> str:
    image = Image.open(path).convert("RGB")
    image.thumbnail((size * 2, size), Image.Resampling.BICUBIC)
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=85)
    return f"data:image/jpeg;base64,{base64.b64encode(buffer.getvalue()).decode()}"


@router.get("/dataset/summary")
def dataset_summary():
    """Return the measured dataset preparation summary."""
    config = get_config()
    stats_path = Path(config.dataset_stats_path)
    if not stats_path.is_file():
        raise HTTPException(
            404, "Dataset statistics not found. Run dataset preparation from the Dataset page."
        )
    with stats_path.open("r", encoding="utf-8") as handle:
        stats = json.load(handle)
    total = stats["all"]

    def compact(summary: dict) -> dict:
        return {k: v for k, v in summary.items() if k != "images_per_patient"}

    return {
        "dataset": stats.get("dataset", "BreakHis"),
        "root": registry.to_project_relative(stats.get("root", config.breakhis_root)),
        "total_images": total["images"],
        "num_patients": total["patients"],
        "class_distribution": total["classes"],
        "magnifications": total["magnifications"],
        "subtypes": total.get("subtypes", {}),
        "magnification": stats["magnification_filter"],
        "split_seed": stats.get("split_seed"),
        "splits": {name: compact(summary) for name, summary in stats["splits"].items()},
        "patient_leakage": stats["patient_leakage"],
        "dataset_available": Path(config.breakhis_root).is_dir(),
    }


@router.get("/datasets")
def list_datasets():
    config = get_config()
    return {
        "datasets": [{
            "name": "breakhis",
            "display_name": "BreakHis",
            "description": "Breast Cancer Histopathological Image Classification (binary)",
            "classes": ["Benign", "Malignant"],
            "available": Path(config.breakhis_root).is_dir(),
            "path": registry.to_project_relative(config.breakhis_root),
            "primary": True,
        }],
    }


class SamplesRequest(BaseModel):
    split: Literal["train", "val", "test", "all"] = "train"
    label: Literal["benign", "malignant", "all"] = "all"
    magnification: str = "all"
    count: int = 12
    seed: Optional[int] = None


@router.post("/dataset/samples")
def dataset_samples(request: SamplesRequest):
    """Return random real BreakHis thumbnails for browsing / picking classifier inputs."""
    records = _manifest()
    if request.split != "all":
        records = [r for r in records if r["split"] == request.split]
    if request.label != "all":
        records = [r for r in records if r["label_name"] == request.label]
    if request.magnification != "all":
        records = [r for r in records if r["magnification"] == request.magnification]
    if not records:
        return {"samples": []}
    rng = random.Random(request.seed)
    chosen = rng.sample(records, min(max(1, min(request.count, 48)), len(records)))
    return {
        "total_matching": len(records),
        "samples": [{
            "image": _thumb(record["path"]),
            "path": registry.to_project_relative(record["path"]),
            "label": record["label_name"],
            "subtype": record.get("subtype"),
            "magnification": record.get("magnification"),
            "patient_id": record.get("patient_id"),
            "split": record.get("split"),
        } for record in chosen],
    }


class PrepareRequest(BaseModel):
    magnification: str = "all"


def _prepare_job(job, request: PrepareRequest) -> dict:
    from backend.data.dataset_manager import (
        build_breakhis_manifest, save_manifest, save_preview_grid, save_statistics,
    )

    config = get_config()
    job.update(10, f"Scanning {registry.to_project_relative(config.breakhis_root)}")
    manifest, stats = build_breakhis_manifest(
        config.breakhis_root, request.magnification, config.train_ratio,
        config.val_ratio, config.test_ratio, config.split_seed,
    )
    job.update(60, f"Discovered {len(manifest)} images from {stats['all']['patients']} patients; "
                   "patient-level split verified with zero leakage")
    save_manifest(manifest, config.manifest_path)
    save_statistics(stats, config.dataset_stats_path)
    job.update(80, "Rendering preprocessing preview grid")
    train = [r for r in manifest if r["split"] == "train"]
    save_preview_grid(train, config.dataset_preview_path, config.image_size, config.random_seed)
    _manifest_cache.clear()
    return {"images": len(manifest), "patients": stats["all"]["patients"]}


@router.post("/dataset/prepare")
def prepare_dataset(request: PrepareRequest):
    """Rebuild the patient-level manifest, statistics and preview (scripts/prepare_dataset.py)."""
    if job_manager.active("prepare_dataset"):
        raise HTTPException(409, "Dataset preparation is already running.")
    job = job_manager.submit(
        "prepare_dataset", "Prepare BreakHis manifest",
        lambda job: _prepare_job(job, request), params=request.model_dump(), uses_gpu=False,
    )
    return {"status": "started", "job": job.to_dict()}
