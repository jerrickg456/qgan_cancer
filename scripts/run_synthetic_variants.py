"""Follow-up experiment: can quantum synthetic images help when used more selectively?

C4-filtered  real + quantum synthetic images that the real-data teacher (C1)
             confidently recognises as their intended class (confidence >= 0.9).
C4-balanced  real + quantum synthetic *benign* images only, added until the two
             classes are balanced (BreakHis train split is ~1:2 benign:malignant).

Both use the same seed, epochs and evaluation as C1/C3/C4. Synthetic images are
only ever added to training data; validation and test stay real patients only.
Results land in results/classifier_runs/<variant>/metrics.json.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from backend.api.classification import TrainClassifierRequest, _train_classifier_job
from backend.api.jobs import ConsoleJob
from backend.config import reload_config
from backend.data.dataset_manager import load_manifest

EXTRA_DIR = "C_extra_benign"


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--min-confidence", type=float, default=0.9)
    parser.add_argument("--skip-generation", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    config = reload_config()
    generated = Path(config.generation_save_dir)
    train = load_manifest(config.manifest_path, "train")
    benign = sum(1 for r in train if r["label_name"] == "benign")
    malignant = len(train) - benign
    have = len(list((generated / "C" / "benign").glob("*.png"))) + len(list((generated / EXTRA_DIR / "benign").glob("*.png")))
    needed = max(0, malignant - benign - have)
    if needed and not args.skip_generation:
        print(f"Generating {needed} extra quantum benign images into data/generated/{EXTRA_DIR}", flush=True)
        subprocess.run([
            sys.executable, str(PROJECT_ROOT / "scripts" / "generate_images.py"), "--ablation", "C",
            "--class-name", "benign", "--num-images", str(needed), "--seed", "5000", "--out-dir", EXTRA_DIR,
        ], cwd=PROJECT_ROOT, check=True)

    results = {}
    for request in (
        TrainClassifierRequest(
            regime="C4", epochs=args.epochs, variant="C4-filtered",
            variant_label=f"Real + teacher-filtered quantum synthetic (conf >= {args.min_confidence})",
            synthetic_dirs=["C"], min_teacher_confidence=args.min_confidence,
        ),
        TrainClassifierRequest(
            regime="C4", epochs=args.epochs, variant="C4-balanced",
            variant_label="Real + quantum synthetic benign (class-balanced)",
            synthetic_dirs=["C", EXTRA_DIR], synthetic_classes=["benign"], balance_classes=True,
        ),
    ):
        print(f"=== {request.variant}", flush=True)
        results[request.variant] = _train_classifier_job(ConsoleJob(), request)
    print(json.dumps(results, indent=2, default=float))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
