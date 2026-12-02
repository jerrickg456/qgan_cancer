"""Evaluation jobs and experiment comparison tables (measured values only)."""

from __future__ import annotations

import json
import random
import subprocess
from datetime import datetime
from pathlib import Path
from typing import Optional

import numpy as np
import torch
from fastapi import APIRouter, HTTPException
from PIL import Image
from pydantic import BaseModel

from backend.api import registry
from backend.api.jobs import job_manager
from backend.config import PROJECT_ROOT, get_config

router = APIRouter()


def _report_path() -> Path:
    return Path(get_config().results_dir) / "evaluation_report.json"


def _load_report() -> dict:
    path = _report_path()
    if path.is_file():
        with path.open("r", encoding="utf-8") as handle:
            return json.load(handle)
    return {"generation": {}, "classifier": {}}


def _git_commit() -> Optional[str]:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=PROJECT_ROOT, text=True, stderr=subprocess.DEVNULL
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def _load_images(paths: list[Path], size: int) -> torch.Tensor:
    images = []
    for path in paths:
        image = Image.open(path).convert("RGB").resize((size, size), Image.Resampling.BICUBIC)
        images.append(torch.from_numpy(np.asarray(image, dtype=np.float32) / 255.0).permute(2, 0, 1))
    return torch.stack(images)


def _classifier_runs() -> dict:
    config = get_config()
    runs = {}
    root = Path(config.results_dir) / "classifier_runs"
    # Core regimes first, then any follow-up variants (e.g. C4-filtered).
    names = list(registry.CLASSIFIER_REGIMES)
    if root.is_dir():
        names += sorted(p.name for p in root.iterdir() if p.is_dir() and p.name not in names)
    for name in names:
        path = root / name / "metrics.json"
        if path.is_file():
            with path.open("r", encoding="utf-8") as handle:
                runs[name] = json.load(handle)
    return runs


def _two_sample_test(real_features: np.ndarray, synthetic_features: np.ndarray) -> dict:
    """Classifier two-sample test: can a linear probe tell real from synthetic?

    A logistic-regression probe on frozen ImageNet EfficientNet-B0 features,
    scored with stratified 5-fold cross-validation. Deterministic and far more
    stable than training a small CNN from scratch. 50% = indistinguishable,
    100% = trivially separable.
    """
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedKFold, cross_val_score
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    from backend.evaluation.realism_test import _interpret_realism

    features = np.concatenate([real_features, synthetic_features])
    labels = np.concatenate([np.zeros(len(real_features)), np.ones(len(synthetic_features))])
    probe = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=3000))
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
    scores = cross_val_score(probe, features, labels, cv=folds, scoring="accuracy")
    accuracy = float(scores.mean())
    return {
        "accuracy": accuracy,
        "accuracy_std": float(scores.std()),
        "fold_accuracies": [float(x) for x in scores],
        "method": "Logistic-regression probe on frozen EfficientNet-B0 features, stratified 5-fold CV",
        "n_real": int(len(real_features)),
        "n_synthetic": int(len(synthetic_features)),
        "interpretation": _interpret_realism(accuracy),
        "disclaimer": "Auxiliary two-sample diagnostic; 50% means a linear probe cannot separate the sets. "
                      "Not proof of medical validity.",
    }


class EvaluateRequest(BaseModel):
    ablations: list[str] = ["C"]
    max_images: int = 200
    run_realism: bool = True
    run_memorization: bool = True


def _evaluate_job(job, request: EvaluateRequest) -> dict:
    from backend.data.dataset_manager import assert_train_only, load_manifest
    from backend.evaluation.fid_kid import compute_fid_kid
    from backend.evaluation.memorization_check import MemorizationChecker
    from backend.utils.seed import set_seed

    config = get_config()
    set_seed(config.random_seed)
    train_records = load_manifest(config.manifest_path, "train")
    assert_train_only(train_records)
    rng = random.Random(config.random_seed)
    report = _load_report()
    report.setdefault("generation", {})
    checker = None
    steps = len(request.ablations)
    for index, ablation in enumerate(request.ablations):
        base = 100.0 * index / steps
        span = 100.0 / steps
        root = registry.generated_root() / ablation
        generated: list[Path] = []
        per_class = {}
        for class_name in registry.CLASS_NAMES:
            files = sorted((root / class_name).glob("*.png"))[-(request.max_images // 2):]
            per_class[class_name] = len(files)
            generated.extend(files)
        if len(generated) < 2:
            raise FileNotFoundError(
                f"Ablation {ablation} has {len(generated)} synthetic images; at least 2 are required."
            )
        # Match the real reference set to the synthetic class balance.
        real_paths = []
        for label, class_name in enumerate(registry.CLASS_NAMES):
            pool = [r for r in train_records if r["label"] == label]
            real_paths += [Path(r["path"]) for r in rng.sample(pool, min(per_class[class_name], len(pool)))]
        job.update(base + 0.05 * span, f"[{ablation}] Loading {len(real_paths)} real + {len(generated)} synthetic images")
        real_images = _load_images(real_paths, config.image_size)
        synthetic_images = _load_images(generated, config.image_size)
        job.check_cancelled()
        job.update(base + 0.15 * span, f"[{ablation}] Computing FID / KID (Inception features)")
        metrics = compute_fid_kid(real_images, synthetic_images, config.fid_batch_size,
                                  config.kid_subset_size, config.device)
        metrics["per_class_counts"] = per_class
        job.check_cancelled()
        if request.run_realism:
            job.update(base + 0.5 * span, f"[{ablation}] Real-vs-synthetic two-sample test (linear probe, 5-fold CV)")
            checker = checker or MemorizationChecker(config.device)
            metrics["realism_classifier"] = _two_sample_test(
                checker.extract_features(real_images, config.fid_batch_size),
                checker.extract_features(synthetic_images, config.fid_batch_size),
            )
        job.check_cancelled()
        if request.run_memorization:
            job.update(base + 0.8 * span, f"[{ablation}] Nearest-neighbour memorization check")
            checker = checker or MemorizationChecker(config.device)
            memo = checker.check(
                real_images, synthetic_images, top_k=config.memorization_top_k,
                batch_size=config.fid_batch_size, warning_threshold=config.memorization_threshold,
            )
            # Reference point: how close are *unseen real patients* (validation
            # split) to the same training images? Synthetic images that are no
            # closer than that show no memorization signal.
            val_records = load_manifest(config.manifest_path, "val")
            val_sample = rng.sample(val_records, min(len(real_paths), len(val_records)))
            baseline = checker.check(
                real_images, _load_images([Path(r["path"]) for r in val_sample], config.image_size),
                top_k=1, batch_size=config.fid_batch_size, warning_threshold=config.memorization_threshold,
            )
            memo.pop("all_distances", None)
            memo["real_baseline"] = {
                "mean_distance": baseline["mean_distance"], "min_distance": baseline["min_distance"],
                "description": "Nearest-train-image distance of real validation-patient images",
            }
            if memo["flagged_near_duplicates"] > 0:
                memo["interpretation"] = (
                    f"Warning — {memo['flagged_near_duplicates']} synthetic images are within the "
                    f"{config.memorization_threshold} near-duplicate threshold of a training image."
                )
            elif memo["mean_distance"] < 0.8 * baseline["mean_distance"]:
                memo["interpretation"] = (
                    "Caution — synthetic images sit closer to training images than unseen real patients do."
                )
            else:
                memo["interpretation"] = (
                    "No memorization signal — no near-duplicates, and synthetic images are no closer to "
                    "training images than unseen real patients are."
                )
            metrics["memorization"] = memo
        metrics["evaluated_at"] = datetime.now().isoformat(timespec="seconds")
        report["generation"][ablation] = metrics
        job.update(base + span, f"[{ablation}] FID {metrics['fid']:.2f} · KID {metrics['kid_mean']:.4f}",
                   **{f"{ablation}_fid": round(metrics["fid"], 3)})

    report["classifier"] = {
        regime: {k: v for k, v in run.items() if k != "history"}
        for regime, run in _classifier_runs().items()
    }
    report.update({
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "git_commit": _git_commit(),
        "dataset": "BreakHis train-patient split only",
        "results_are_measured": True,
    })
    path = _report_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        json.dump(report, handle, indent=2, sort_keys=True, default=float)
        handle.write("\n")
    return {ablation: {"fid": report["generation"][ablation]["fid"],
                       "kid_mean": report["generation"][ablation]["kid_mean"]}
            for ablation in request.ablations}


@router.post("/evaluation/run")
def run_evaluation(request: EvaluateRequest):
    """Measure FID / KID / realism / memorization for saved synthetic batches."""
    if not request.ablations:
        raise HTTPException(422, "Choose at least one ablation.")
    for ablation in request.ablations:
        if ablation not in registry.ABLATIONS:
            raise HTTPException(422, f"Unknown ablation {ablation}")
        root = registry.generated_root() / ablation
        if len(list(root.glob("*/*.png"))) < 2:
            raise HTTPException(
                409, f"Ablation {ablation} has fewer than 2 synthetic images. Generate a batch first."
            )
    if not 4 <= request.max_images <= 2000:
        raise HTTPException(422, "max_images must be between 4 and 2000")
    if job_manager.active("evaluate"):
        raise HTTPException(409, "An evaluation is already running.")
    job = job_manager.submit(
        "evaluate", f"Evaluate synthetic sets {', '.join(request.ablations)}",
        lambda job: _evaluate_job(job, request), params=request.model_dump(),
    )
    return {"status": "started", "job": job.to_dict()}


@router.get("/experiments")
def get_experiments():
    """Generation (A/B/C) and classifier (C1/C3/C4) comparison tables."""
    report = _load_report()
    generation_rows = []
    for ablation, spec in registry.ABLATIONS.items():
        metrics = report.get("generation", {}).get(ablation)
        root = registry.generated_root() / ablation
        counts = {name: len(list((root / name).glob("*.png"))) for name in registry.CLASS_NAMES}
        if not metrics and not any(counts.values()) and ablation not in ("A", "B", "C"):
            continue
        generation_rows.append({
            "id": ablation,
            "name": spec["name"],
            "quantum": spec["quantum"],
            "diffusion": spec["diffusion"],
            "gan": spec["gan"],
            "synthetic_counts": counts,
            "fid": metrics.get("fid") if metrics else None,
            "kid": metrics.get("kid_mean") if metrics else None,
            "kid_std": metrics.get("kid_std") if metrics else None,
            "realism_accuracy": (metrics.get("realism_classifier") or {}).get("accuracy") if metrics else None,
            "realism_std": (metrics.get("realism_classifier") or {}).get("accuracy_std") if metrics else None,
            "memorization": {
                k: (metrics.get("memorization") or {}).get(k)
                for k in ("mean_distance", "min_distance", "flagged_near_duplicates", "interpretation", "real_baseline")
            } if metrics and metrics.get("memorization") else None,
            "realism_interpretation": (metrics.get("realism_classifier") or {}).get("interpretation") if metrics else None,
            "evaluated_at": metrics.get("evaluated_at") if metrics else None,
            "status": "Measured" if metrics else ("Images ready" if any(counts.values()) else "Not yet run"),
        })

    classifier_rows = []
    runs = _classifier_runs()
    specs = dict(registry.CLASSIFIER_REGIMES)
    for name, run in runs.items():
        if name not in specs:
            specs[name] = {"name": run.get("name", name), "synthetic_ablation": run.get("synthetic_ablation")}
    for regime, spec in specs.items():
        run = runs.get(regime)
        val = (run or {}).get("validation_metrics") or {}
        test = (run or {}).get("test_metrics") or {}
        classifier_rows.append({
            "id": regime,
            "name": spec["name"],
            "synthetic_ablation": spec["synthetic_ablation"],
            "trained": registry.classifier_checkpoint(regime).is_file(),
            "status": "Measured" if run else (
                "Checkpoint only" if registry.classifier_checkpoint(regime).is_file() else "Not yet run"
            ),
            "validation": {k: val.get(k) for k in ("accuracy", "precision", "recall", "f1", "roc_auc", "specificity")},
            "test": {k: test.get(k) for k in ("accuracy", "precision", "recall", "f1", "roc_auc", "specificity")} if test else None,
            "confusion_matrix": (test or val).get("confusion_matrix"),
            "roc_curve": (test or val).get("roc_curve"),
            "history": (run or {}).get("history"),
            "real_training_images": (run or {}).get("real_training_images"),
            "synthetic_training_images": (run or {}).get("synthetic_training_images"),
            "completed_at": (run or {}).get("completed_at"),
        })
    return {
        "generation": generation_rows,
        "classifier": classifier_rows,
        "report_created_at": report.get("created_at"),
        "notes": [
            "All values are measured from local runs; nothing is estimated or fabricated.",
            "FID/KID at a few hundred samples are noisy: compare ablations relative to each other only.",
            "Synthetic images are only ever added to classifier training data, never validation or test.",
        ],
    }


@router.post("/experiments/run")
def run_experiment_from_api():
    raise HTTPException(
        410, "Use the Training, Generation and Evaluation pages, which run each step as a tracked job.",
    )
