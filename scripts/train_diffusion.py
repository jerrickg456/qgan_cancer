"""Train the classical or quantum-conditioned DDPM on train patients only."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from backend.config import reload_config
from backend.data.dataset_manager import assert_train_only, load_manifest
from backend.data.tensor_cache import TensorBatches, build_tensor_cache
from backend.models.factory import build_conditioner, build_diffusion
from backend.training.train_diffusion import train_diffusion
from backend.utils.logging_utils import ExperimentLogger
from backend.utils.seed import set_seed


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(PROJECT_ROOT / "config" / "config.yaml"))
    parser.add_argument("--conditioning", choices=("classical", "quantum"), default="quantum")
    parser.add_argument("--epochs", type=int, help="Total epoch target (default: config)")
    parser.add_argument("--resume", help="Checkpoint to resume from (default: latest.pt if present)")
    parser.add_argument("--no-resume", action="store_true", help="Start from random weights.")
    parser.add_argument("--smoke-test", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    config = reload_config(args.config)
    set_seed(config.random_seed)
    records = load_manifest(config.manifest_path, split="train")
    assert_train_only(records)
    images, labels = build_tensor_cache(
        records, config.image_size, Path(config.manifest_path).parent,
        progress=lambda i, n: print(f"\rcaching {i}/{n}", end="", flush=True),
    )
    print(f"\n{len(images)} train images cached at {config.image_size}px")
    batches = TensorBatches(images, labels, config.diffusion_batch_size, config.device)
    model = build_diffusion(config)
    conditioner = build_conditioner(config, args.conditioning)

    if args.smoke_test:
        x, y = next(iter(batches))
        with torch.no_grad():
            cond = conditioner(torch.randn(len(x), config.latent_dim), y.cpu()).to(config.device)
            loss = model.to(config.device)(x, cond)
        print(json.dumps({"status": "smoke_test_passed", "conditioning": args.conditioning,
                          "loss": float(loss), "image_shape": list(x.shape),
                          "conditioning_shape": list(cond.shape)}, indent=2))
        return 0

    checkpoint_dir = Path(config.checkpoint_dir) / "diffusion" / args.conditioning
    resume_from = args.resume
    if resume_from is None and not args.no_resume and (checkpoint_dir / "latest.pt").is_file():
        resume_from = str(checkpoint_dir / "latest.pt")
    print(f"{'Resuming from ' + resume_from if resume_from else 'Starting new run'} ({args.conditioning})")
    logger = ExperimentLogger(config.log_dir, f"diffusion_{args.conditioning}", resume=bool(resume_from))
    logger.log_config(config.to_dict() | {"conditioning_mode": args.conditioning})
    try:
        history = train_diffusion(
            model, batches, conditioner, config.latent_dim,
            args.epochs or config.diffusion_epochs, config.diffusion_lr,
            config.diffusion_grad_accum, config.mixed_precision, str(checkpoint_dir),
            config.save_every_epochs, config.device, logger,
            resume_from=resume_from, ema_decay=config.ema_decay,
            warmup_steps=config.diffusion_warmup_steps,
            sample_dir=str(Path(config.results_dir) / "samples" / f"diffusion_{args.conditioning}"),
            sample_every=config.diffusion_sample_every, guidance_scale=config.guidance_scale,
            diffusion_config={"beta_schedule": config.beta_schedule, "timesteps": config.diffusion_timesteps},
        )
        logger.log_metrics({"best_loss": history["best_loss"]})
        logger.finish("completed")
    except Exception:
        logger.finish("failed")
        raise
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
