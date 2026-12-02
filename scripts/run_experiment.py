"""Run a named, traceable QDiff-GAN experiment as an ordered pipeline."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def command(script: str, *args: str) -> list[str]:
    return [sys.executable, str(PROJECT_ROOT / "scripts" / script), *args]


def build_commands(name: str) -> list[list[str]]:
    stages = {
        "gan-only": [
            command("train_gan_refiner.py", "--mode", "gan_only", "--class-name", class_name)
            for class_name in ("benign", "malignant")
        ] + [
            command("generate_images.py", "--ablation", "A", "--class-name", class_name, "--num-images", "500")
            for class_name in ("benign", "malignant")
        ],
        "classical": [command("train_diffusion.py", "--conditioning", "classical")] + [
            command("train_gan_refiner.py", "--mode", "classical", "--class-name", class_name)
            for class_name in ("benign", "malignant")
        ] + [
            command("generate_images.py", "--ablation", "B", "--class-name", class_name, "--num-images", "500")
            for class_name in ("benign", "malignant")
        ],
        "quantum": [command("train_diffusion.py", "--conditioning", "quantum")] + [
            command("train_gan_refiner.py", "--mode", "quantum", "--class-name", class_name)
            for class_name in ("benign", "malignant")
        ] + [
            command("generate_images.py", "--ablation", "C", "--class-name", class_name, "--num-images", "500")
            for class_name in ("benign", "malignant")
        ],
        "classifiers": [
            command("train_classifier.py", "--regime", regime)
            for regime in ("C1", "C3", "C4")
        ],
        "evaluation": [command("evaluate.py")],
    }
    if name == "full-core":
        commands = [command("prepare_dataset.py")]
        for stage in ("gan-only", "classical", "quantum", "classifiers", "evaluation"):
            commands.extend(stages[stage])
        return commands
    return [command("prepare_dataset.py"), *stages[name]]


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "name",
        choices=("gan-only", "classical", "quantum", "classifiers", "evaluation", "full-core"),
    )
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    commands = build_commands(args.name)
    if args.dry_run:
        print(json.dumps({"experiment": args.name, "commands": commands}, indent=2))
        return 0
    for stage in commands:
        subprocess.run(stage, cwd=PROJECT_ROOT, check=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

