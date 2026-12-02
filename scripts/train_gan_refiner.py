"""Train GAN-only (A) or diffusion-refinement (B/C) GANs on train patients only."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from backend.config import reload_config
from backend.training.run_gan import run_gan_training


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(PROJECT_ROOT / "config" / "config.yaml"))
    parser.add_argument("--mode", choices=("gan_only", "classical", "quantum"), required=True)
    parser.add_argument("--class-name", choices=("benign", "malignant", "both"), required=True)
    parser.add_argument("--epochs", type=int)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    config = reload_config(args.config)
    classes = ("benign", "malignant") if args.class_name == "both" else (args.class_name,)
    for class_name in classes:
        print(f"== {args.mode} GAN · {class_name}", flush=True)
        history = run_gan_training(
            config, args.mode, class_name, args.epochs or config.gan_epochs,
            progress_callback=lambda e, t, loss: print(f"epoch {e}/{t} G={loss:.4f}", flush=True),
        )
        print(f"done: final G loss {history['g_losses'][-1]:.4f}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
