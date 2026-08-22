"""Train the classical or quantum-conditioned DDPM on train patients only."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from backend.config import reload_config
from backend.data.dataset_loader import HistopathologyDataset
from backend.data.dataset_manager import assert_train_only, load_manifest
from backend.data.preprocessing import get_generation_transforms
from backend.models.factory import build_conditioner, build_diffusion
from backend.training.train_diffusion import train_diffusion
from backend.utils.logging_utils import ExperimentLogger
from backend.utils.seed import set_seed


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(PROJECT_ROOT / "config" / "config.yaml"))
    parser.add_argument("--conditioning", choices=("classical", "quantum"), default="classical")
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--resume")
    parser.add_argument("--smoke-test", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    config = reload_config(args.config)
    set_seed(config.random_seed)
    records = load_manifest(config.manifest_path, split="train")
    assert_train_only(records)
    dataset = HistopathologyDataset(records, config.image_size, is_training=False)
    dataset.transform = get_generation_transforms(config.image_size)
    loader = DataLoader(
        dataset,
        batch_size=config.diffusion_batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=config.device.type == "cuda",
    )

    model = build_diffusion(config)
    conditioner = build_conditioner(config, args.conditioning)
    if args.smoke_test:
        images, labels = next(iter(loader))
        with torch.no_grad():
            cond = conditioner(
                torch.randn(len(images), config.latent_dim), labels
            )
            loss = model(images, cond)
        print(json.dumps({
            "status": "smoke_test_passed",
            "conditioning": args.conditioning,
            "loss": float(loss),
            "image_shape": list(images.shape),
            "conditioning_shape": list(cond.shape),
            "conditioning_dtype": str(cond.dtype),
        }, indent=2))
        return 0

    checkpoint_dir = Path(config.checkpoint_dir) / "diffusion" / args.conditioning
    logger = ExperimentLogger(config.log_dir, f"diffusion_{args.conditioning}")
    logger.log_config(config.to_dict() | {"conditioning_mode": args.conditioning})
    try:
        history = train_diffusion(
            model,
            loader,
            conditioner,
            config.latent_dim,
            args.epochs or config.diffusion_epochs,
            config.diffusion_lr,
            config.diffusion_grad_accum,
            config.mixed_precision,
            str(checkpoint_dir),
            config.save_every_epochs,
            config.device,
            logger,
            resume_from=args.resume,
        )
        logger.log_metrics({"best_loss": history["best_loss"]})
        logger.finish("completed")
    except Exception:
        logger.finish("failed")
        raise
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

