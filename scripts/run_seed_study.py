"""Multi-seed confirmation of C1 (real only) vs C4-filtered (real + teacher-filtered
quantum synthetic). The existing seed-42 runs in results/classifier_runs/{C1,C4-filtered}
count as the first seed; this trains the extra seeds and writes mean ± std to
results/seed_study.json. Per-seed runs are stored under classifier_runs/seeds/.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from backend.api.classification import TrainClassifierRequest, _train_classifier_job
from backend.api.jobs import ConsoleJob
from backend.config import reload_config

METRICS = ("accuracy", "f1", "roc_auc", "sensitivity", "specificity")


def request_for(name: str, seed: int, epochs: int) -> TrainClassifierRequest:
    if name == "C1":
        return TrainClassifierRequest(regime="C1", epochs=epochs, seed=seed, variant=f"seeds/C1-s{seed}",
                                      variant_label="Real only")
    return TrainClassifierRequest(
        regime="C4", epochs=epochs, seed=seed, variant=f"seeds/C4-filtered-s{seed}",
        variant_label="Real + teacher-filtered quantum synthetic (conf >= 0.9)",
        synthetic_dirs=["C"], min_teacher_confidence=0.9,
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, nargs="+", default=[1, 2])
    parser.add_argument("--epochs", type=int, default=12)
    args = parser.parse_args()
    config = reload_config()
    runs_root = Path(config.results_dir) / "classifier_runs"

    for seed in args.seeds:
        for name in ("C1", "C4-filtered"):
            target = runs_root / "seeds" / f"{name}-s{seed}" / "metrics.json"
            if target.is_file():
                print(f"skip {name} seed {seed} (already measured)", flush=True)
                continue
            print(f"=== {name} seed {seed}", flush=True)
            _train_classifier_job(ConsoleJob(), request_for(name, seed, args.epochs))

    summary = {}
    for name in ("C1", "C4-filtered"):
        files = [runs_root / name / "metrics.json"] + [
            runs_root / "seeds" / f"{name}-s{seed}" / "metrics.json" for seed in args.seeds
        ]
        tests = [json.loads(f.read_text(encoding="utf-8"))["test_metrics"] for f in files if f.is_file()]
        summary[name] = {
            "runs": len(tests),
            **{m: {"mean": statistics.mean(t[m] for t in tests),
                   "std": statistics.stdev(t[m] for t in tests) if len(tests) > 1 else 0.0,
                   "values": [t[m] for t in tests]} for m in METRICS},
        }
    out = Path(config.results_dir) / "seed_study.json"
    out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    for name, data in summary.items():
        print(name, {m: f"{data[m]['mean']:.4f} ± {data[m]['std']:.4f}" for m in METRICS}, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
