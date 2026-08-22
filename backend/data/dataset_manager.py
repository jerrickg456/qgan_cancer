"""BreakHis discovery, patient-safe splitting, manifests, and visual QA."""

from __future__ import annotations

import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Iterable

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from backend.data.dataset_loader import scan_breakhis
from backend.data.preprocessing import (
    denormalize_minusone_one,
    get_generation_transforms,
)

SPLITS = ("train", "val", "test")


def _partition_patients(
    patients: list[str], train_ratio: float, val_ratio: float, seed: int
) -> tuple[set[str], set[str], set[str]]:
    """Deterministically partition one class of patients across three splits."""
    patients = sorted(patients)
    random.Random(seed).shuffle(patients)
    count = len(patients)
    if count < 3:
        raise ValueError("Each class needs at least three patients for train/val/test splitting")

    n_train = max(1, int(count * train_ratio))
    n_val = max(1, int(count * val_ratio))
    if n_train + n_val >= count:
        n_train = max(1, count - 2)
        n_val = 1

    return (
        set(patients[:n_train]),
        set(patients[n_train : n_train + n_val]),
        set(patients[n_train + n_val :]),
    )


def stratified_patient_split(
    records: list[dict],
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
) -> dict[str, list[dict]]:
    """Split at patient level while preserving both diagnosis classes."""
    if not records:
        raise ValueError("Cannot split an empty BreakHis manifest")
    if abs(train_ratio + val_ratio + test_ratio - 1.0) > 1e-8:
        raise ValueError("train_ratio + val_ratio + test_ratio must equal 1")

    patient_labels: dict[str, set[int]] = defaultdict(set)
    for record in records:
        patient_labels[record["patient_id"]].add(int(record["label"]))
    mixed = [patient for patient, labels in patient_labels.items() if len(labels) != 1]
    if mixed:
        raise ValueError(f"Patients mapped to multiple labels: {mixed[:5]}")

    by_label: dict[int, list[str]] = defaultdict(list)
    for patient, labels in patient_labels.items():
        by_label[next(iter(labels))].append(patient)

    assigned: dict[str, set[str]] = {split: set() for split in SPLITS}
    for label, patients in sorted(by_label.items()):
        partitions = _partition_patients(patients, train_ratio, val_ratio, seed + label)
        for split, patient_set in zip(SPLITS, partitions):
            assigned[split].update(patient_set)

    split_records: dict[str, list[dict]] = {split: [] for split in SPLITS}
    for record in records:
        matches = [split for split in SPLITS if record["patient_id"] in assigned[split]]
        if len(matches) != 1:
            raise AssertionError(f"Patient assignment failure for {record['patient_id']}")
        split_records[matches[0]].append({**record, "split": matches[0]})

    assert_no_patient_leakage(split_records)
    return split_records


def assert_no_patient_leakage(split_records: dict[str, list[dict]]) -> None:
    """Raise when a patient occurs in more than one split."""
    patient_sets = {
        split: {record["patient_id"] for record in split_records.get(split, [])}
        for split in SPLITS
    }
    for index, left in enumerate(SPLITS):
        for right in SPLITS[index + 1 :]:
            overlap = patient_sets[left] & patient_sets[right]
            if overlap:
                raise AssertionError(
                    f"Patient leakage between {left} and {right}: {sorted(overlap)[:5]}"
                )


def assert_train_only(records: Iterable[dict]) -> None:
    """Guard generative training against val/test patient leakage."""
    invalid = [record for record in records if record.get("split") != "train"]
    if invalid:
        example = invalid[0]
        raise AssertionError(
            "Generative models may only use split='train'; "
            f"found {example.get('split')!r} for patient {example.get('patient_id')}"
        )


def summarize(records: Iterable[dict]) -> dict:
    records = list(records)
    patient_counts = Counter(record["patient_id"] for record in records)
    return {
        "images": len(records),
        "patients": len(patient_counts),
        "classes": dict(sorted(Counter(record["label_name"] for record in records).items())),
        "magnifications": dict(
            sorted(Counter(record["magnification"] for record in records).items())
        ),
        "subtypes": dict(sorted(Counter(record["subtype"] for record in records).items())),
        "images_per_patient": dict(sorted(patient_counts.items())),
    }


def build_breakhis_manifest(
    root: str | Path,
    magnification: str = "all",
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
) -> tuple[list[dict], dict]:
    root = Path(root).resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"BreakHis directory not found: {root}")

    records = scan_breakhis(str(root), magnification)
    if not records:
        raise RuntimeError(f"No BreakHis PNG images discovered under: {root}")

    split_records = stratified_patient_split(
        records, train_ratio, val_ratio, test_ratio, seed
    )
    manifest = [record for split in SPLITS for record in split_records[split]]
    stats = {
        "dataset": "BreakHis",
        "root": str(root),
        "magnification_filter": magnification,
        "split_seed": seed,
        "patient_leakage": False,
        "all": summarize(manifest),
        "splits": {split: summarize(split_records[split]) for split in SPLITS},
    }
    return manifest, stats


def save_manifest(manifest: list[dict], destination: str | Path) -> Path:
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", encoding="utf-8", newline="\n") as handle:
        for record in manifest:
            handle.write(json.dumps(record, sort_keys=True) + "\n")
    return destination


def load_manifest(path: str | Path, split: str | None = None) -> list[dict]:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(
            f"Manifest not found: {path}. Run `python scripts/prepare_dataset.py` first."
        )
    with path.open("r", encoding="utf-8") as handle:
        records = [json.loads(line) for line in handle if line.strip()]
    if split is not None:
        records = [record for record in records if record.get("split") == split]
    return records


def save_statistics(stats: dict, destination: str | Path) -> Path:
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", encoding="utf-8", newline="\n") as handle:
        json.dump(stats, handle, indent=2, sort_keys=True)
        handle.write("\n")
    return destination


def save_preview_grid(
    records: list[dict], destination: str | Path, image_size: int = 64, seed: int = 42
) -> Path:
    """Save 16 raw and the matching 16 normalized/augmented training views."""
    if len(records) < 16:
        raise ValueError("At least 16 records are required for the dataset preview")
    chosen = random.Random(seed).sample(records, 16)
    transform = get_generation_transforms(image_size)

    figure, axes = plt.subplots(8, 4, figsize=(12, 22))
    for index, record in enumerate(chosen):
        raw = np.asarray(Image.open(record["path"]).convert("RGB"))
        processed = transform(image=raw)["image"]
        processed = (
            denormalize_minusone_one(processed).clamp(0, 1).permute(1, 2, 0).numpy()
        )
        row = (index // 4) * 2
        column = index % 4
        axes[row, column].imshow(raw)
        axes[row, column].set_title(
            f"Raw · {record['label_name']} · {record['magnification']}", fontsize=9
        )
        axes[row + 1, column].imshow(processed)
        axes[row + 1, column].set_title("64×64 generative transform", fontsize=9)
    for axis in axes.flat:
        axis.axis("off")
    figure.suptitle("QDiff-GAN · BreakHis preprocessing QA", fontsize=18, y=0.995)
    figure.tight_layout()

    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(destination, dpi=160, bbox_inches="tight")
    plt.close(figure)
    return destination

