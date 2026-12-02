"""
Structured logging and experiment tracking.

Saves structured JSON logs to results/logs/ for every training run
with full experiment metadata.
"""

import json
import logging
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

import torch


def setup_logger(name: str, log_file: Optional[str] = None,
                 level: int = logging.INFO) -> logging.Logger:
    """Create a logger with console and optional file output."""
    logger = logging.getLogger(name)
    logger.setLevel(level)
    
    if not logger.handlers:
        fmt = logging.Formatter(
            "[%(asctime)s] %(name)s %(levelname)s: %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        # Console
        ch = logging.StreamHandler()
        ch.setFormatter(fmt)
        logger.addHandler(ch)
        # File
        if log_file:
            Path(log_file).parent.mkdir(parents=True, exist_ok=True)
            fh = logging.FileHandler(log_file)
            fh.setFormatter(fmt)
            logger.addHandler(fh)
    
    return logger


class ExperimentLogger:
    """
    Logs experiment metadata, metrics, and configuration to JSON files.
    
    Each experiment run produces a JSON file in log_dir containing
    all parameters, metrics, and system information.
    """

    def __init__(self, log_dir: str, experiment_id: Optional[str] = None, resume: bool = False):
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        
        if experiment_id is None:
            experiment_id = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.experiment_id = experiment_id
        
        self.data: dict[str, Any] = {
            "experiment_id": experiment_id,
            "start_time": datetime.now().isoformat(),
            "end_time": None,
            "status": "running",
            "system": self._get_system_info(),
            "config": {},
            "metrics": {},
            "history": [],
        }
        self._start_time = time.time()
        existing = self.log_dir / f"{experiment_id}.json"
        if resume and existing.is_file():
            # Continue the per-epoch history of an interrupted / extended run.
            try:
                with open(existing, "r", encoding="utf-8") as handle:
                    previous = json.load(handle)
                self.data["history"] = previous.get("history", [])
                self.data["start_time"] = previous.get("start_time", self.data["start_time"])
            except (OSError, json.JSONDecodeError):
                pass
        self.logger = setup_logger(
            f"exp.{experiment_id}",
            str(self.log_dir / f"{experiment_id}.log"),
        )
    
    def _get_system_info(self) -> dict:
        """Collect system and hardware information."""
        info = {
            "pytorch_version": torch.__version__,
            "cuda_available": torch.cuda.is_available(),
        }
        if torch.cuda.is_available():
            info["gpu_name"] = torch.cuda.get_device_name(0)
            props = torch.cuda.get_device_properties(0)
            info["vram_total_gb"] = round(props.total_memory / (1024 ** 3), 2)
        return info
    
    def log_config(self, config: dict) -> None:
        """Log experiment configuration."""
        self.data["config"] = config
        self.logger.info(f"Config: {json.dumps(config, indent=2, default=str)}")
    
    def log_metric(self, name: str, value: Any, step: Optional[int] = None) -> None:
        """Log a single metric value."""
        self.data["metrics"][name] = value
        if step is not None:
            self.data["history"].append({
                "step": step, "metric": name, "value": value,
                "time": time.time() - self._start_time,
            })
        self.logger.info(f"Metric {name}: {value}" + (f" (step {step})" if step else ""))
        if step is not None:
            self._save()

    def _save(self) -> str:
        """Persist the log so dashboards can plot curves while training runs."""
        log_path = self.log_dir / f"{self.experiment_id}.json"
        tmp = log_path.with_suffix(".json.tmp")
        with open(tmp, "w", encoding="utf-8") as handle:
            json.dump(self.data, handle, indent=2, default=str)
        tmp.replace(log_path)
        return str(log_path)
    
    def log_metrics(self, metrics: dict, step: Optional[int] = None) -> None:
        """Log multiple metrics at once."""
        for name, value in metrics.items():
            self.log_metric(name, value, step)
    
    def finish(self, status: str = "completed") -> str:
        """Finalize and save the experiment log. Returns the log file path."""
        self.data["end_time"] = datetime.now().isoformat()
        self.data["status"] = status
        self.data["training_time_seconds"] = round(time.time() - self._start_time, 2)
        
        log_path = self._save()
        
        self.logger.info(f"Experiment {self.experiment_id} {status}. Saved to {log_path}")
        return str(log_path)
