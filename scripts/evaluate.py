"""Evaluate saved synthetic sets (A/B/C …) against real train-patient images.

Measures FID, KID, a real-vs-synthetic realism classifier and a nearest-neighbour
memorization check, and folds in any classifier results from
results/classifier_runs. Uses exactly the same routine as the dashboard's
Results page and writes results/evaluation_report.json. Nothing is fabricated:
ablations without saved images are reported as missing.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from backend.api.experiments import EvaluateRequest, _evaluate_job
from backend.api.jobs import ConsoleJob
from backend.config import reload_config


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default=str(PROJECT_ROOT / "config" / "config.yaml"))
    parser.add_argument("--ablations", nargs="+", default=["A", "B", "C"],
                        choices=("A", "B", "C", "diffusion_quantum", "diffusion_classical"))
    parser.add_argument("--max-images", type=int, default=1000, help="Synthetic images per set (split across classes)")
    parser.add_argument("--skip-realism", action="store_true")
    parser.add_argument("--skip-memorization", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    config = reload_config(args.config)
    available = [
        a for a in args.ablations
        if len(list((Path(config.generation_save_dir) / a).glob("*/*.png"))) >= 2
    ]
    missing = sorted(set(args.ablations) - set(available))
    if missing:
        print(f"Skipping ablations without generated images: {', '.join(missing)}")
    if not available:
        raise SystemExit("No generated images found; run generate_images.py first.")
    result = _evaluate_job(ConsoleJob(), EvaluateRequest(
        ablations=available, max_images=args.max_images,
        run_realism=not args.skip_realism, run_memorization=not args.skip_memorization,
    ))
    print(json.dumps({"report": str(Path(config.results_dir) / "evaluation_report.json"), **result}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
