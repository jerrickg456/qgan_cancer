"""
Experiment manager for running reproducible experiments and ablation studies.

Pre-defined experiments:
  C1: Real only → EfficientNet-B0
  C2: Real + standard augmentation → EfficientNet-B0
  C3: Real + classical generative synthetic → EfficientNet-B0
  C4: Real + quantum-enhanced synthetic → EfficientNet-B0

Ablation configurations:
  A: GAN only
  B: Diffusion only
  C: Diffusion + GAN
  D: Quantum + Diffusion
  E: Quantum + Diffusion + GAN
  F: Classical + Diffusion + GAN

Results are only populated after actual experiments. Never fabricated.
"""

import json
import subprocess
import time
from datetime import datetime
from pathlib import Path
from typing import Optional

import torch

from backend.config import Config


# Locked core generation ablations. Additional configurations can be added as
# stretch experiments after A/B/C have measured results.
ABLATION_CONFIGS = {
    "A": {"name": "GAN only", "quantum": False, "diffusion": False, "gan": True},
    "B": {"name": "Classical diffusion + GAN", "quantum": False, "diffusion": True, "gan": True},
    "C": {"name": "Quantum diffusion + GAN", "quantum": True, "diffusion": True, "gan": True},
}

CLASSIFIER_EXPERIMENTS = {
    "C1": {"name": "Real only", "use_synthetic": False, "use_augmentation": False},
    "C3": {"name": "Real + Classical Synthetic", "use_synthetic": True, "quantum_synthetic": False},
    "C4": {"name": "Real + Quantum Synthetic", "use_synthetic": True, "quantum_synthetic": True},
}


class ExperimentManager:
    """
    Manages experiment runs, configurations, and results.
    
    Each experiment gets a unique ID and saves all metadata,
    configuration, and results for reproducibility.
    """
    
    def __init__(self, experiments_dir: str = "experiments"):
        self.experiments_dir = Path(experiments_dir)
        self.experiments_dir.mkdir(parents=True, exist_ok=True)
        self._results_cache: dict = {}
    
    def create_experiment(
        self,
        name: str,
        config: dict,
        experiment_type: str = "ablation",
    ) -> str:
        """
        Create a new experiment record.
        
        Returns experiment_id.
        """
        exp_id = datetime.now().strftime("%Y%m%d_%H%M%S") + f"_{name}"
        exp_dir = self.experiments_dir / exp_id
        exp_dir.mkdir(parents=True, exist_ok=True)
        
        metadata = {
            "experiment_id": exp_id,
            "name": name,
            "type": experiment_type,
            "config": config,
            "created_at": datetime.now().isoformat(),
            "status": "pending",
            "results": None,
            "system_info": self._get_system_info(),
            "git_commit": self._git_commit(),
        }
        
        with open(exp_dir / "metadata.json", "w") as f:
            json.dump(metadata, f, indent=2, default=str)
        
        return exp_id
    
    def update_experiment(
        self,
        exp_id: str,
        status: str = "running",
        results: Optional[dict] = None,
    ) -> None:
        """Update experiment status and results."""
        exp_dir = self.experiments_dir / exp_id
        meta_path = exp_dir / "metadata.json"
        
        if meta_path.exists():
            with open(meta_path, "r") as f:
                metadata = json.load(f)
        else:
            metadata = {}
        
        metadata["status"] = status
        if status == "running" and not metadata.get("started_at"):
            metadata["started_at"] = datetime.now().isoformat()
        if results:
            metadata["results"] = results
            metadata["completed_at"] = datetime.now().isoformat()
            if metadata.get("started_at"):
                started = datetime.fromisoformat(metadata["started_at"])
                metadata["duration_seconds"] = (
                    datetime.now() - started
                ).total_seconds()
        
        with open(meta_path, "w") as f:
            json.dump(metadata, f, indent=2, default=str)
    
    def get_all_experiments(self) -> list[dict]:
        """Get summaries of all experiments."""
        experiments = []
        
        for exp_dir in sorted(self.experiments_dir.iterdir()):
            meta_path = exp_dir / "metadata.json"
            if meta_path.exists():
                with open(meta_path, "r") as f:
                    experiments.append(json.load(f))
        
        return experiments
    
    def get_experiment(self, exp_id: str) -> Optional[dict]:
        """Get a specific experiment's data."""
        meta_path = self.experiments_dir / exp_id / "metadata.json"
        if meta_path.exists():
            with open(meta_path, "r") as f:
                return json.load(f)
        return None
    
    def get_ablation_table(self) -> dict:
        """
        Get the ablation comparison table.
        
        Returns data for:
        Config | FID↓ | KID↓ | F1↑ | AUC↑ | Time
        
        Only populated with actual results, never fabricated.
        """
        table = {"columns": ["Config", "FID ↓", "KID ↓", "F1 ↑", "AUC ↑", "Time (s)"], "rows": []}
        
        for config_id, config in ABLATION_CONFIGS.items():
            row = {
                "id": config_id,
                "name": config["name"],
                "fid": None,
                "kid": None,
                "f1": None,
                "auc": None,
                "time": None,
                "status": "Not yet run",
            }
            
            # Look for completed experiment with this config
            for exp in self.get_all_experiments():
                if (exp.get("type") == "ablation" and
                    exp.get("config", {}).get("ablation_id") == config_id and
                    exp.get("status") == "completed" and
                    exp.get("results")):
                    
                    results = exp["results"]
                    row["fid"] = results.get("fid")
                    row["kid"] = results.get("kid_mean")
                    row["f1"] = results.get("f1")
                    row["auc"] = results.get("roc_auc")
                    row["time"] = results.get("training_time")
                    row["status"] = "Completed"
                    break
            
            table["rows"].append(row)
        
        return table
    
    def get_classifier_comparison(self) -> dict:
        """Get classifier experiment comparison table."""
        table = {
            "columns": ["Experiment", "Accuracy ↑", "Precision ↑", "Recall ↑",
                         "F1 ↑", "AUC ↑", "Status"],
            "rows": [],
        }
        
        for exp_id, exp_config in CLASSIFIER_EXPERIMENTS.items():
            row = {
                "id": exp_id,
                "name": exp_config["name"],
                "accuracy": None,
                "precision": None,
                "recall": None,
                "f1": None,
                "auc": None,
                "status": "Not yet run",
            }
            
            for exp in self.get_all_experiments():
                if (exp.get("type") == "classifier" and
                    exp.get("config", {}).get("classifier_exp_id") == exp_id and
                    exp.get("status") == "completed" and
                    exp.get("results")):
                    
                    results = exp["results"]
                    row["accuracy"] = results.get("accuracy")
                    row["precision"] = results.get("precision")
                    row["recall"] = results.get("recall")
                    row["f1"] = results.get("f1")
                    row["auc"] = results.get("roc_auc")
                    row["status"] = "Completed"
                    break
            
            table["rows"].append(row)
        
        return table
    
    def _get_system_info(self) -> dict:
        """Collect system info for experiment metadata."""
        info = {
            "pytorch_version": torch.__version__,
            "cuda_available": torch.cuda.is_available(),
        }
        if torch.cuda.is_available():
            info["gpu_name"] = torch.cuda.get_device_name(0)
            props = torch.cuda.get_device_properties(0)
            info["vram_total_gb"] = round(props.total_memory / (1024 ** 3), 2)
        return info

    @staticmethod
    def _git_commit() -> Optional[str]:
        try:
            return subprocess.check_output(
                ["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL
            ).strip()
        except (OSError, subprocess.CalledProcessError):
            return None
