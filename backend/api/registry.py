"""Shared, cached access to trained checkpoints for the API layer.

Loading a 100 MB checkpoint (or building EfficientNet) on every request made
the old endpoints slow and blocked the server. Models are cached here and
invalidated automatically when the checkpoint file changes on disk (for
example after a training job finishes).
"""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Optional

import torch

from backend.config import PROJECT_ROOT, get_config

CLASS_NAMES = ("benign", "malignant")
CLASSIFIER_REGIMES = {
    "C1": {"name": "Real only", "synthetic_ablation": None},
    "C3": {"name": "Real + classical synthetic (B)", "synthetic_ablation": "B"},
    "C4": {"name": "Real + quantum synthetic (C)", "synthetic_ablation": "C"},
}
ABLATIONS = {
    "A": {"name": "GAN only", "quantum": False, "diffusion": False, "gan": True},
    "B": {"name": "Classical diffusion + GAN", "quantum": False, "diffusion": True, "gan": True},
    "C": {"name": "Quantum diffusion + GAN", "quantum": True, "diffusion": True, "gan": True},
    "diffusion_quantum": {"name": "Quantum diffusion only", "quantum": True, "diffusion": True, "gan": False},
    "diffusion_classical": {"name": "Classical diffusion only", "quantum": False, "diffusion": True, "gan": False},
}

_lock = threading.RLock()
_cache: dict = {}
_meta_cache: dict = {}


def _mtime(path: Path) -> Optional[float]:
    try:
        return path.stat().st_mtime
    except OSError:
        return None


def checkpoint_meta(path: Path) -> dict:
    """Return lightweight checkpoint metadata, cached by modification time."""
    path = Path(path)
    mtime = _mtime(path)
    if mtime is None:
        return {"ready": False, "path": str(path), "epoch": None, "size_mb": 0.0}
    key = str(path)
    cached = _meta_cache.get(key)
    if cached and cached[0] == mtime:
        return cached[1]
    meta = {"ready": True, "path": str(path), "epoch": None,
            "size_mb": round(path.stat().st_size / 1024 ** 2, 2)}
    try:
        # mmap avoids reading ~100 MB of weights just to inspect a few metadata fields.
        ckpt = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
        meta["epoch"] = int(ckpt.get("epoch", -1))
        for field in ("loss", "val_accuracy"):
            if field in ckpt:
                meta[field] = float(ckpt[field])
        if "val_metrics" in ckpt:
            meta["val_metrics"] = {
                k: v for k, v in ckpt["val_metrics"].items()
                if isinstance(v, (int, float))
            }
        del ckpt
    except Exception as error:  # noqa: BLE001
        meta["ready"] = False
        meta["error"] = str(error)
    _meta_cache[key] = (mtime, meta)
    return meta


# --- Paths -----------------------------------------------------------------

def checkpoint_root() -> Path:
    return Path(get_config().checkpoint_dir)


def diffusion_checkpoint(mode: str) -> Path:
    from backend.models.factory import preferred_checkpoint

    return preferred_checkpoint(checkpoint_root() / "diffusion" / mode)


def gan_checkpoint(mode: str, class_name: str) -> Path:
    return checkpoint_root() / "gan" / mode / class_name / "latest.pt"


def classifier_checkpoint(regime: str) -> Path:
    return checkpoint_root() / "classifier" / regime / "best.pt"


def generated_root() -> Path:
    return Path(get_config().generation_save_dir)


def to_project_relative(path: Path | str) -> str:
    path = Path(path).resolve()
    try:
        return path.relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        return str(path)


# --- Classifier ------------------------------------------------------------

def available_classifier_regimes() -> list[str]:
    return [regime for regime in CLASSIFIER_REGIMES if classifier_checkpoint(regime).is_file()]


def resolve_regime(regime: Optional[str]) -> str:
    """Pick the requested regime, else the configured one, else any trained one."""
    config = get_config()
    if regime:
        if regime not in CLASSIFIER_REGIMES:
            raise ValueError(f"Unknown classifier regime {regime}")
        if not classifier_checkpoint(regime).is_file():
            raise FileNotFoundError(
                f"Classifier regime {regime} has not been trained yet "
                f"({to_project_relative(classifier_checkpoint(regime))} is missing)."
            )
        return regime
    if classifier_checkpoint(config.classifier_active_regime).is_file():
        return config.classifier_active_regime
    available = available_classifier_regimes()
    if not available:
        raise FileNotFoundError(
            "No trained classifier found. Train regime C1 (real data) from the Training page first."
        )
    return available[0]


def get_classifier(regime: str):
    """Return an eval-mode classifier for ``regime`` on the configured device."""
    from backend.models.classifier import HistopathologyClassifier

    config = get_config()
    path = classifier_checkpoint(regime)
    mtime = _mtime(path)
    if mtime is None:
        raise FileNotFoundError(f"Classifier checkpoint not found: {path}")
    key = ("classifier", regime)
    with _lock:
        cached = _cache.get(key)
        if cached and cached[0] == mtime:
            return cached[1]
        # Pretrained ImageNet weights are irrelevant here: the checkpoint
        # replaces every parameter, so skip the download.
        model = HistopathologyClassifier(
            num_classes=config.num_classes, pretrained=False,
            input_size=config.classifier_image_size,
        )
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
        model.load_state_dict(checkpoint["model_state_dict"])
        model = model.to(config.device).eval()
        _cache[key] = (mtime, model)
        return model


# --- Generators ------------------------------------------------------------

def get_generation_models(mode: str, use_diffusion: bool, use_gan: bool, class_name: str) -> dict:
    """Load (cached) diffusion + conditioner and the class-specific GAN refiner.

    ``mode`` is "quantum" or "classical" (conditioning). For GAN-only
    generation the "gan_only" refiner namespace is used.
    """
    from backend.models.factory import (
        build_conditioner, build_diffusion, build_gan,
        load_diffusion_checkpoint, load_gan_checkpoint, require_checkpoint,
    )

    config = get_config()
    result: dict = {"diffusion": None, "conditioner": None, "gan": None,
                    "diffusion_checkpoint": None, "gan_checkpoint": None}
    with _lock:
        if use_diffusion:
            path = require_checkpoint(diffusion_checkpoint(mode))
            key = ("diffusion", mode)
            mtime = _mtime(path)
            cached = _cache.get(key)
            if not cached or cached[0] != (str(path), mtime):
                diffusion = build_diffusion(config)
                conditioner = build_conditioner(config, mode)
                load_diffusion_checkpoint(diffusion, conditioner, path, torch.device("cpu"))
                diffusion = diffusion.to(config.device).eval()
                # PennyLane default.qubit runs on CPU; the classical MLP can follow the UNet.
                conditioner = conditioner.to(
                    "cpu" if mode == "quantum" else config.device
                ).float().eval()
                cached = ((str(path), mtime), (diffusion, conditioner))
                _cache[key] = cached
            result["diffusion"], result["conditioner"] = cached[1]
            result["diffusion_checkpoint"] = str(path)
        if use_gan:
            gan_mode = mode if use_diffusion else "gan_only"
            path = require_checkpoint(gan_checkpoint(gan_mode, class_name))
            key = ("gan", gan_mode, class_name)
            mtime = _mtime(path)
            cached = _cache.get(key)
            if not cached or cached[0] != mtime:
                gan = build_gan(config)
                load_gan_checkpoint(gan, path, torch.device("cpu"))
                gan = gan.to(config.device).eval()
                cached = (mtime, gan)
                _cache[key] = cached
            result["gan"] = cached[1]
            result["gan_checkpoint"] = str(path)
    return result


def get_trained_conditioner(mode: str = "quantum"):
    """Return the conditioner trained jointly with the diffusion model, if any."""
    path = diffusion_checkpoint(mode)
    if not path.is_file():
        return None, None
    models = get_generation_models(mode, True, False, "benign")
    return models["conditioner"], str(path)


def clear_cache() -> None:
    with _lock:
        _cache.clear()
        _meta_cache.clear()
