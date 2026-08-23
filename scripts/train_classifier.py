"""Train EfficientNet-B0 under the C1, C3, or C4 research regime."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
from torch.utils.data import ConcatDataset, DataLoader

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from backend.config import reload_config
from backend.data.dataset_loader import HistopathologyDataset
from backend.data.dataset_manager import assert_train_only, load_manifest
from backend.models.classifier import HistopathologyClassifier
from backend.training.train_classifier import evaluate_classifier, train_classifier
from backend.utils.logging_utils import ExperimentLogger
from backend.utils.seed import set_seed

REGIMES = {
    "C1": {"name": "real only", "synthetic_ablation": None},
    "C3": {"name": "real + classical synthetic", "synthetic_ablation": "B"},
    "C4": {"name": "real + quantum synthetic", "synthetic_ablation": "C"},
}


def synthetic_records(root: Path) -> list[dict]:
    records = []
    for label, class_name in ((0, "benign"), (1, "malignant")):
        for path in sorted((root / class_name).glob("*.png")):
            records.append({
                "path": str(path.resolve()),
                "label": label,
                "label_name": class_name,
                "patient_id": f"synthetic:{path.stem}",
                "magnification": "synthetic",
                "subtype": "synthetic",
                "split": "train",
            })
    return records


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(PROJECT_ROOT / "config" / "config.yaml"))
    parser.add_argument("--regime", choices=REGIMES, required=True)
    parser.add_argument("--epochs", type=int)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    config = reload_config(args.config)
    set_seed(config.random_seed)
    train_records = load_manifest(config.manifest_path, "train")
    val_records = load_manifest(config.manifest_path, "val")
    assert_train_only(train_records)

    real_train = HistopathologyDataset(
        train_records, config.classifier_image_size, is_training=True,
        augmentation_enabled=config.augmentation_enabled,
    )
    datasets = [real_train]
    synthetic_ablation = REGIMES[args.regime]["synthetic_ablation"]
    if synthetic_ablation:
        generated_root = Path(config.generation_save_dir) / synthetic_ablation
        generated_records = synthetic_records(generated_root)
        if not generated_records:
            raise FileNotFoundError(
                f"No generated PNGs found in {generated_root}; generate both classes first."
            )
        assert_train_only(generated_records)
        datasets.append(
            HistopathologyDataset(
                generated_records, config.classifier_image_size, is_training=True,
                augmentation_enabled=config.augmentation_enabled,
            )
        )

    train_dataset = datasets[0] if len(datasets) == 1 else ConcatDataset(datasets)
    val_dataset = HistopathologyDataset(
        val_records, config.classifier_image_size, is_training=False
    )
    train_loader = DataLoader(
        train_dataset,
        batch_size=config.classifier_batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=config.device.type == "cuda",
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=config.classifier_batch_size,
        shuffle=False,
        num_workers=0,
    )

    model = HistopathologyClassifier(
        config.num_classes,
        config.classifier_pretrained,
        input_size=config.classifier_image_size,
    )
    checkpoint_dir = Path(config.checkpoint_dir) / "classifier" / args.regime
    result_dir = Path(config.results_dir) / "classifier_runs" / args.regime
    result_dir.mkdir(parents=True, exist_ok=True)
    logger = ExperimentLogger(config.log_dir, f"classifier_{args.regime}")
    logger.log_config(config.to_dict() | {
        "classifier_regime": args.regime,
        "synthetic_ablation": synthetic_ablation,
        "real_training_images": len(train_records),
        "combined_training_images": len(train_dataset),
    })
    try:
        history = train_classifier(
            model,
            train_loader,
            val_loader,
            args.epochs or config.classifier_epochs,
            config.classifier_lr,
            config.classifier_weight_decay,
            config.classifier_grad_accum,
            config.mixed_precision,
            config.early_stopping_patience,
            str(checkpoint_dir),
            config.device,
            logger,
        )
        best = torch.load(
            checkpoint_dir / "best.pt", map_location=config.device, weights_only=False
        )
        model.load_state_dict(best["model_state_dict"])
        metrics = evaluate_classifier(
            model.to(config.device),
            val_loader,
            torch.nn.CrossEntropyLoss(),
            config.device,
            config.mixed_precision,
        )
        payload = {
            "regime": args.regime,
            "name": REGIMES[args.regime]["name"],
            "history": history,
            "validation_metrics": metrics,
            "checkpoint": str(checkpoint_dir / "best.pt"),
            "real_training_images": len(train_records),
            "combined_training_images": len(train_dataset),
        }
        with (result_dir / "metrics.json").open(
            "w", encoding="utf-8", newline="\n"
        ) as handle:
            json.dump(payload, handle, indent=2, sort_keys=True)
            handle.write("\n")
        logger.log_metrics(metrics)
        logger.finish("completed")
    except Exception:
        logger.finish("failed")
        raise
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
