"""Create the real BreakHis manifest, patient split, stats, and preview grid."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from backend.config import reload_config
from backend.data.dataset_manager import (
    build_breakhis_manifest,
    save_manifest,
    save_preview_grid,
    save_statistics,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(PROJECT_ROOT / "config" / "config.yaml"))
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    config = reload_config(args.config)
    manifest, stats = build_breakhis_manifest(
        root=config.breakhis_root,
        magnification=config.magnification,
        train_ratio=config.train_ratio,
        val_ratio=config.val_ratio,
        test_ratio=config.test_ratio,
        seed=config.split_seed,
    )
    manifest_path = save_manifest(manifest, config.manifest_path)
    stats_path = save_statistics(stats, config.dataset_stats_path)
    preview_path = save_preview_grid(
        [record for record in manifest if record["split"] == "train"],
        config.dataset_preview_path,
        config.image_size,
        config.random_seed,
    )

    print(json.dumps({
        "manifest": str(manifest_path),
        "statistics": str(stats_path),
        "preview": str(preview_path),
        "images": stats["all"]["images"],
        "patients": stats["all"]["patients"],
        "patient_leakage": stats["patient_leakage"],
        "splits": {
            split: {
                "images": values["images"],
                "patients": values["patients"],
                "classes": values["classes"],
            }
            for split, values in stats["splits"].items()
        },
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

