"""Generate labeled images from strict A/B/C trained ablation checkpoints."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from backend.config import reload_config
from backend.generation.pipeline import GenerationPipeline
from backend.models.factory import (
    build_conditioner,
    build_diffusion,
    build_gan,
    load_diffusion_checkpoint,
    load_gan_checkpoint,
    preferred_checkpoint,
)
from backend.utils.seed import set_seed


CORE_CONFIGS = {
    "A": {"name": "GAN only", "conditioning": None, "diffusion": False, "gan": True},
    "B": {"name": "Classical diffusion + GAN", "conditioning": "classical", "diffusion": True, "gan": True},
    "C": {"name": "Quantum diffusion + GAN", "conditioning": "quantum", "diffusion": True, "gan": True},
}


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(PROJECT_ROOT / "config" / "config.yaml"))
    parser.add_argument("--ablation", choices=CORE_CONFIGS, required=True)
    parser.add_argument("--class-name", choices=("benign", "malignant"), required=True)
    parser.add_argument("--num-images", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--guidance-scale", type=float, help="Classifier-free guidance (default: config)")
    parser.add_argument("--out-dir", help="Folder name under data/generated (default: the ablation id)")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    config = reload_config(args.config)
    class_label_for_seed = 0 if args.class_name == "benign" else 1
    # Independent noise per class: with one shared seed, benign image i and
    # malignant image i would start from identical noise and be near-twins.
    seed = args.seed + 1_000_003 * class_label_for_seed
    set_seed(seed)
    spec = CORE_CONFIGS[args.ablation]
    class_label = 0 if args.class_name == "benign" else 1

    diffusion = build_diffusion(config) if spec["diffusion"] else None
    conditioner = build_conditioner(config, spec["conditioning"]) if spec["conditioning"] else None
    gan = build_gan(config) if spec["gan"] else None
    diffusion_path = None
    gan_path = None
    if diffusion is not None:
        diffusion_path = preferred_checkpoint(
            Path(config.checkpoint_dir) / "diffusion" / spec["conditioning"]
        )
        load_diffusion_checkpoint(diffusion, conditioner, diffusion_path, config.device)
    if gan is not None:
        gan_folder = "gan_only" if args.ablation == "A" else spec["conditioning"]
        gan_path = Path(config.checkpoint_dir) / "gan" / gan_folder / args.class_name / "latest.pt"
        load_gan_checkpoint(gan, gan_path, config.device)

    pipeline = GenerationPipeline(
        diffusion,
        gan,
        quantum_layer=conditioner if spec["conditioning"] == "quantum" else None,
        classical_layer=conditioner if spec["conditioning"] == "classical" else None,
        latent_dim=config.latent_dim,
        conditioning_dim=config.conditioning_dim,
        device=config.device,
        diffusion_ready=diffusion is not None,
        gan_ready=gan is not None,
        diffusion_checkpoint=str(diffusion_path) if diffusion_path else None,
        gan_checkpoint=str(gan_path) if gan_path else None,
    )
    images = pipeline.generate(
        args.num_images,
        class_label,
        use_quantum=spec["conditioning"] == "quantum",
        use_diffusion=spec["diffusion"],
        use_gan=spec["gan"],
        sampling_method=config.sampling_method,
        ddim_steps=config.ddim_steps,
        seed=seed,
        guidance_scale=args.guidance_scale if args.guidance_scale is not None else config.guidance_scale,
    )
    destination = Path(config.generation_save_dir) / (args.out_dir or args.ablation)
    paths = pipeline.save_generated_images(
        images,
        args.class_name,
        str(destination),
        metadata={
            "ablation": args.ablation,
            "ablation_name": spec["name"],
            "class_label": class_label,
            "quantum": spec["conditioning"] == "quantum",
            "diffusion": spec["diffusion"],
            "gan": spec["gan"],
            "sampling_method": config.sampling_method,
            "diffusion_steps": config.ddim_steps,
            "guidance_scale": args.guidance_scale if args.guidance_scale is not None else config.guidance_scale,
            "seed": seed,
        },
    )
    print(json.dumps({"generated": len(paths), "directory": str(destination)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
