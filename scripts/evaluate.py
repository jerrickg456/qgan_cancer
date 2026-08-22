"""Evaluate real train images against generated A/B/C batches without fabrication."""

from __future__ import annotations

import argparse
import json
import random
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from backend.config import reload_config
from backend.data.dataset_manager import assert_train_only, load_manifest
from backend.evaluation.fid_kid import compute_fid_kid
from backend.evaluation.memorization_check import MemorizationChecker
from backend.evaluation.realism_test import run_realism_test
from backend.utils.seed import set_seed


def load_images(paths: list[Path], size: int) -> torch.Tensor:
    images = []
    for path in paths:
        image = Image.open(path).convert("RGB").resize((size, size), Image.Resampling.BICUBIC)
        array = np.asarray(image, dtype=np.float32) / 255.0
        images.append(torch.from_numpy(array).permute(2, 0, 1))
    if not images:
        raise ValueError("No images were supplied")
    return torch.stack(images)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(PROJECT_ROOT / "config" / "config.yaml"))
    parser.add_argument("--ablations", nargs="+", choices=("A", "B", "C"), default=["A", "B", "C"])
    parser.add_argument("--skip-realism", action="store_true")
    parser.add_argument("--skip-memorization", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    config = reload_config(args.config)
    set_seed(config.random_seed)
    train_records = load_manifest(config.manifest_path, "train")
    assert_train_only(train_records)
    rng = random.Random(config.random_seed)

    report = {
        "created_at": datetime.now().isoformat(),
        "git_commit": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=PROJECT_ROOT, text=True
        ).strip(),
        "dataset": "BreakHis train-patient split only",
        "results_are_measured": True,
        "generation": {},
        "classifier": {},
    }
    checker = None
    for ablation in args.ablations:
        generated_paths = sorted(
            (Path(config.generation_save_dir) / ablation).glob("*/*.png")
        )
        if not generated_paths:
            raise FileNotFoundError(
                f"No generated images for ablation {ablation}; run generate_images.py first."
            )
        count = min(len(generated_paths), len(train_records))
        real_records = rng.sample(train_records, count)
        real_images = load_images([Path(record["path"]) for record in real_records], config.image_size)
        generated_images = load_images(generated_paths[:count], config.image_size)
        metrics = compute_fid_kid(
            real_images,
            generated_images,
            config.fid_batch_size,
            config.kid_subset_size,
            config.device,
        )
        if not args.skip_realism:
            metrics["realism_classifier"] = run_realism_test(
                real_images,
                generated_images,
                epochs=config.realism_test_epochs,
                batch_size=config.fid_batch_size,
                device=config.device,
            )
        if not args.skip_memorization:
            checker = checker or MemorizationChecker(config.device)
            metrics["memorization"] = checker.check(
                real_images,
                generated_images,
                top_k=config.memorization_top_k,
                batch_size=config.fid_batch_size,
                warning_threshold=config.memorization_threshold,
            )
        report["generation"][ablation] = metrics

    for regime in ("C1", "C3", "C4"):
        path = Path(config.results_dir) / "classifier_runs" / regime / "metrics.json"
        if path.is_file():
            with path.open("r", encoding="utf-8") as handle:
                report["classifier"][regime] = json.load(handle)

    destination = Path(config.results_dir) / "evaluation_report.json"
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", encoding="utf-8", newline="\n") as handle:
        json.dump(report, handle, indent=2, sort_keys=True)
        handle.write("\n")
    print(json.dumps({"report": str(destination), "ablations": args.ablations}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
