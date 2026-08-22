"""Experiments API endpoints."""

from fastapi import APIRouter, HTTPException
from backend.config import get_config, PROJECT_ROOT
from backend.experiments.experiment_manager import (
    ExperimentManager, ABLATION_CONFIGS, CLASSIFIER_EXPERIMENTS,
)

router = APIRouter()

_manager = None


def _get_manager():
    global _manager
    if _manager is None:
        _manager = ExperimentManager(str(PROJECT_ROOT / "experiments"))
    return _manager


@router.post("/experiments/run")
async def run_experiment_from_api():
    """Keep long, mode-specific experiments explicit and terminal-driven."""
    raise HTTPException(
        501,
        "Use python scripts/run_experiment.py <name>; inspect with --dry-run first.",
    )


@router.get("/experiments")
async def get_experiments():
    """Get all experiment results and comparison tables."""
    manager = _get_manager()
    
    return {
        "experiments": manager.get_all_experiments(),
        "ablation_table": manager.get_ablation_table(),
        "classifier_comparison": manager.get_classifier_comparison(),
        "ablation_configs": ABLATION_CONFIGS,
        "classifier_configs": CLASSIFIER_EXPERIMENTS,
    }
