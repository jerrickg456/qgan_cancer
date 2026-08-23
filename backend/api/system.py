"""System / health and model-readiness API endpoints."""

from pathlib import Path

from fastapi import APIRouter, HTTPException
from backend.config import get_config
from backend.models.factory import preferred_checkpoint

router = APIRouter()

# Global training status tracker
training_status = {
    "diffusion": {"running": False, "epoch": 0, "total_epochs": 0, "loss": None, "progress": 0},
    "gan": {"running": False, "epoch": 0, "total_epochs": 0, "loss": None, "progress": 0},
    "classifier": {"running": False, "epoch": 0, "total_epochs": 0, "accuracy": None, "progress": 0},
}


@router.get("/health")
async def health_check():
    """Health check with GPU info."""
    config = get_config()
    return {
        "status": "healthy",
        "project": config.project_name,
        "gpu_info": config.get_gpu_info(),
        "config_summary": {
            "image_size": config.image_size,
            "num_qubits": config.num_qubits,
            "diffusion_timesteps": config.diffusion_timesteps,
            "mixed_precision": config.mixed_precision,
        },
    }


@router.get("/training/status")
async def get_training_status():
    """Get current training progress for all models."""
    return training_status


def _checkpoint_status(path: Path) -> dict:
    """Return lightweight checkpoint metadata without loading model weights."""
    ready = path.is_file() and path.stat().st_size > 0
    return {
        "ready": ready,
        "path": str(path),
        "size_mb": round(path.stat().st_size / (1024 ** 2), 2) if ready else 0.0,
    }


@router.get("/models/status")
async def get_model_status():
    """Report which strict checkpoint combinations are ready for the UI."""
    config = get_config()
    root = Path(config.checkpoint_dir)
    diffusion = {
        mode: _checkpoint_status(preferred_checkpoint(root / "diffusion" / mode))
        for mode in ("quantum", "classical")
    }
    gan = {
        mode: {
            class_name: _checkpoint_status(
                root / "gan" / mode / class_name / "latest.pt"
            )
            for class_name in ("benign", "malignant")
        }
        for mode in ("quantum", "classical", "gan_only")
    }
    classifier = _checkpoint_status(
        root / "classifier" / config.classifier_active_regime / "best.pt"
    )
    classifier["regime"] = config.classifier_active_regime
    return {
        "device": str(config.device),
        "diffusion": diffusion,
        "gan": gan,
        "classifier": classifier,
    }


@router.get("/results")
async def get_all_results():
    """Get all saved evaluation results."""
    import json
    from pathlib import Path
    
    config = get_config()
    results_dir = Path(config.log_dir)
    
    results = []
    if results_dir.exists():
        for f in sorted(results_dir.glob("*.json")):
            with open(f) as fh:
                results.append(json.load(fh))
    
    return {"results": results}


@router.get("/evaluation")
async def get_evaluation_report():
    """Return the consolidated measured evaluation report when present."""
    import json
    from pathlib import Path

    config = get_config()
    report_path = Path(config.results_dir) / "evaluation_report.json"
    if not report_path.is_file():
        raise HTTPException(
            404, "Evaluation report not found. Generate A/B/C batches and run scripts/evaluate.py."
        )
    with report_path.open("r", encoding="utf-8") as handle:
        return json.load(handle)
