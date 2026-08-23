"""Train GAN-only or diffusion-refinement ablations on train patients only."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from backend.config import reload_config
from backend.data.dataset_loader import HistopathologyDataset
from backend.data.dataset_manager import assert_train_only, load_manifest
from backend.data.preprocessing import get_generation_transforms
from backend.models.factory import (
    build_conditioner,
    build_diffusion,
    build_gan,
    load_diffusion_checkpoint,
    preferred_checkpoint,
)
from backend.training.train_gan import train_gan
from backend.utils.logging_utils import ExperimentLogger
from backend.utils.seed import set_seed


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(PROJECT_ROOT / "config" / "config.yaml"))
    parser.add_argument("--mode", choices=("gan_only", "classical", "quantum"), required=True)
    parser.add_argument("--class-name", choices=("benign", "malignant"), required=True)
    parser.add_argument("--epochs", type=int)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    config = reload_config(args.config)
    set_seed(config.random_seed)
    label = 0 if args.class_name == "benign" else 1
    records = [
        record for record in load_manifest(config.manifest_path, "train")
        if record["label"] == label
    ]
    assert_train_only(records)
    dataset = HistopathologyDataset(records, config.image_size, is_training=False)
    dataset.transform = get_generation_transforms(config.image_size)
    loader = DataLoader(
        dataset,
        batch_size=config.gan_batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=config.device.type == "cuda",
    )

    diffusion = None
    conditioner = None
    input_mode = "noise" if args.mode == "gan_only" else "diffusion"
    if input_mode == "diffusion":
        diffusion = build_diffusion(config)
        conditioner = build_conditioner(config, args.mode)
        diffusion_checkpoint = preferred_checkpoint(
            Path(config.checkpoint_dir) / "diffusion" / args.mode
        )
        load_diffusion_checkpoint(
            diffusion, conditioner, diffusion_checkpoint, config.device
        )

    gan = build_gan(config)
    checkpoint_dir = Path(config.checkpoint_dir) / "gan" / args.mode / args.class_name
    logger = ExperimentLogger(config.log_dir, f"gan_{args.mode}_{args.class_name}")
    logger.log_config(config.to_dict() | {
        "gan_mode": args.mode,
        "class_name": args.class_name,
        "input_mode": input_mode,
    })
    try:
        history = train_gan(
            gan,
            loader,
            diffusion,
            conditioner,
            config.latent_dim,
            args.epochs or config.gan_epochs,
            config.gan_grad_accum,
            config.mixed_precision,
            str(checkpoint_dir),
            config.save_every_epochs,
            config.device,
            logger,
            input_mode=input_mode,
            learning_rate=config.gan_lr,
            beta1=config.gan_beta1,
            beta2=config.gan_beta2,
            ddim_steps=min(20, config.ddim_steps),
        )
        logger.log_metrics({
            "final_generator_loss": history["g_losses"][-1],
            "final_discriminator_loss": history["d_losses"][-1],
        })
        logger.finish("completed")
    except Exception:
        logger.finish("failed")
        raise
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
