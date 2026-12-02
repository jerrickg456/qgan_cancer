"""Train EfficientNet-B0 under the C1, C3, or C4 research regime.

C1: real train patients only
C3: real + classical synthetic images (data/generated/B)
C4: real + quantum synthetic images (data/generated/C)

Uses exactly the same routine as the dashboard's Training page and writes
results/classifier_runs/<regime>/metrics.json with validation and test metrics.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from backend.api.classification import TrainClassifierRequest, _train_classifier_job
from backend.api.jobs import ConsoleJob
from backend.config import reload_config


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default=str(PROJECT_ROOT / "config" / "config.yaml"))
    parser.add_argument("--regime", choices=("C1", "C3", "C4"), required=True)
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--max-synthetic-per-class", type=int)
    parser.add_argument("--skip-test", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    config = reload_config(args.config)
    request = TrainClassifierRequest(
        regime=args.regime,
        epochs=args.epochs or config.classifier_epochs,
        max_synthetic_per_class=args.max_synthetic_per_class,
        evaluate_test=not args.skip_test,
    )
    result = _train_classifier_job(ConsoleJob(), request)
    print(json.dumps(result, indent=2, default=float))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
