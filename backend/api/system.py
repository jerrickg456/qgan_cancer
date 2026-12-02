"""System, health and model-readiness endpoints."""

from __future__ import annotations

import json
import platform
import sys
from pathlib import Path

import torch
from fastapi import APIRouter, HTTPException

from backend.api import registry
from backend.api.jobs import job_manager
from backend.config import get_config

router = APIRouter()


@router.get("/health")
def health_check():
    config = get_config()
    return {
        "status": "healthy",
        "project": config.project_name,
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "torch": torch.__version__,
        "gpu_info": config.get_gpu_info(),
        "config_summary": {
            "image_size": config.image_size,
            "classifier_image_size": config.classifier_image_size,
            "num_qubits": config.num_qubits,
            "quantum_layers": config.quantum_layers,
            "diffusion_timesteps": config.diffusion_timesteps,
            "ddim_steps": config.ddim_steps,
            "mixed_precision": config.mixed_precision,
            "diffusion_epochs": config.diffusion_epochs,
        },
        "groq_configured": bool(__import__("os").getenv("GROQ_API_KEY")),
    }


def _status(path: Path, required_epochs: int | None = None) -> dict:
    meta = dict(registry.checkpoint_meta(path))
    meta["path"] = registry.to_project_relative(meta["path"])
    epoch = meta.get("epoch")
    meta["epochs_completed"] = epoch + 1 if isinstance(epoch, int) and epoch >= 0 else None
    meta["required_epochs"] = required_epochs
    meta["training_complete"] = bool(
        meta["ready"] and (
            required_epochs is None
            or (meta["epochs_completed"] or 0) >= required_epochs
        )
    )
    return meta


@router.get("/models/status")
def get_model_status():
    """Checkpoint readiness for every generator / classifier combination."""
    config = get_config()
    diffusion = {
        mode: _status(registry.diffusion_checkpoint(mode), config.diffusion_epochs)
        for mode in ("quantum", "classical")
    }
    gan = {
        mode: {name: _status(registry.gan_checkpoint(mode, name)) for name in registry.CLASS_NAMES}
        for mode in ("quantum", "classical", "gan_only")
    }
    classifiers = {regime: _status(registry.classifier_checkpoint(regime))
                   for regime in registry.CLASSIFIER_REGIMES}

    def ablation_ready(ablation: str) -> dict:
        spec = registry.ABLATIONS[ablation]
        mode = "quantum" if spec["quantum"] else "classical"
        needs = []
        if spec["diffusion"]:
            needs.append(diffusion[mode]["ready"])
        if spec["gan"]:
            gan_mode = mode if spec["diffusion"] else "gan_only"
            per_class = {name: gan[gan_mode][name]["ready"] for name in registry.CLASS_NAMES}
        else:
            per_class = {name: True for name in registry.CLASS_NAMES}
        base = all(needs)
        return {
            "name": spec["name"],
            "ready": {name: base and per_class[name] for name in registry.CLASS_NAMES},
        }

    synthetic = {}
    for ablation in registry.ABLATIONS:
        root = registry.generated_root() / ablation
        synthetic[ablation] = {
            name: len(list((root / name).glob("*.png"))) for name in registry.CLASS_NAMES
        }

    return {
        "device": str(config.device),
        "diffusion": diffusion,
        "gan": gan,
        "classifier": classifiers.get(config.classifier_active_regime) | {
            "regime": config.classifier_active_regime
        },
        "classifiers": classifiers,
        "ablations": {key: ablation_ready(key) for key in registry.ABLATIONS},
        "synthetic_counts": synthetic,
        "active_jobs": [job.to_dict() for job in job_manager.active()],
    }


@router.get("/training/status")
def get_training_status():
    """Backward-compatible summary of running jobs per model family."""
    summary = {}
    for kind, key in (("train_diffusion", "diffusion"), ("train_gan", "gan"),
                      ("train_classifier", "classifier")):
        active = job_manager.active(kind)
        job = active[0] if active else None
        summary[key] = {
            "running": job is not None,
            "progress": job.progress if job else 0,
            "message": job.message if job else None,
            "job_id": job.id if job else None,
        }
    return summary


@router.get("/training/history")
def training_history():
    """Per-epoch loss curves recorded by the experiment logger."""
    config = get_config()
    runs = []
    for path in sorted(Path(config.log_dir).glob("*.json")):
        try:
            with path.open("r", encoding="utf-8") as handle:
                data = json.load(handle)
        except (OSError, json.JSONDecodeError):
            continue
        series: dict[str, list] = {}
        for entry in data.get("history", []):
            series.setdefault(entry["metric"], []).append(
                {"step": entry["step"], "value": entry["value"]}
            )
        runs.append({
            "id": data.get("experiment_id", path.stem),
            "status": data.get("status"),
            "start_time": data.get("start_time"),
            "end_time": data.get("end_time"),
            "metrics": data.get("metrics", {}),
            "series": series,
        })
    return {"runs": runs}


@router.get("/training/samples")
def training_samples():
    """Per-epoch sample grids written during diffusion training and GAN refinement previews."""
    root = Path(get_config().results_dir) / "samples"
    runs = []
    if root.is_dir():
        for folder in sorted(p for p in root.iterdir() if p.is_dir()):
            grids = sorted(folder.glob("*.png"))
            if grids:
                runs.append({
                    "id": folder.name,
                    "grids": [{"name": g.stem, "url": f"/static/samples/{folder.name}/{g.name}"} for g in grids],
                })
        singles = sorted(root.glob("*.png"))
        if singles:
            runs.append({
                "id": "gan_refiners",
                "grids": [{"name": g.stem, "url": f"/static/samples/{g.name}"} for g in singles],
            })
    return {"runs": runs}


@router.get("/evaluation")
def get_evaluation_report():
    config = get_config()
    report_path = Path(config.results_dir) / "evaluation_report.json"
    if not report_path.is_file():
        raise HTTPException(
            404, "No evaluation report yet. Generate synthetic images and run an evaluation."
        )
    with report_path.open("r", encoding="utf-8") as handle:
        return json.load(handle)
