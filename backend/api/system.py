"""System / health API endpoints."""

from fastapi import APIRouter, HTTPException
from backend.config import get_config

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
