"""
Dataset loaders for BreakHis and BACH histopathology datasets.

BreakHis: Primary dataset with patient-level splitting to prevent data leakage.
BACH: Secondary dataset for external/cross-dataset generalization evaluation.

BreakHis directory structure expected:
  BreaKHis_v1/histology_slides/breast/
    benign/SOB/
      adenosis/SOB_B_A-14-22549AB-40-001.png ...
      fibroadenoma/...
      phyllodes_tumor/...
      tubular_adenoma/...
    malignant/SOB/
      ductal_carcinoma/SOB_M_DC-14-2523-40-001.png ...
      lobular_carcinoma/...
      mucinous_carcinoma/...
      papillary_carcinoma/...

Patient ID extracted from filename: SOB_B_A-14-22549AB -> patient "14-22549AB"

BACH directory structure expected:
  BACH/
    Normal/
    Benign/
    InSitu/
    Invasive/
"""

import os
import re
import json
from pathlib import Path
from collections import defaultdict
from typing import Optional

import numpy as np
from PIL import Image
from sklearn.model_selection import GroupShuffleSplit
from torch.utils.data import Dataset

from backend.data.preprocessing import get_train_transforms, get_eval_transforms


# --- BreakHis ---

# Map BreakHis subtypes to binary labels
BREAKHIS_BENIGN_SUBTYPES = [
    "adenosis", "fibroadenoma", "phyllodes_tumor", "tubular_adenoma"
]
BREAKHIS_MALIGNANT_SUBTYPES = [
    "ductal_carcinoma", "lobular_carcinoma",
    "mucinous_carcinoma", "papillary_carcinoma"
]
BREAKHIS_LABEL_MAP = {"benign": 0, "malignant": 1}
BREAKHIS_LABEL_NAMES = {0: "Benign", 1: "Malignant"}

# BACH classes
BACH_LABEL_MAP = {"Normal": 0, "Benign": 1, "InSitu": 2, "Invasive": 3}
BACH_LABEL_NAMES = {0: "Normal", 1: "Benign", 2: "In Situ", 3: "Invasive"}


def extract_breakhis_patient_id(filename: str) -> str:
    """
    Extract patient ID from BreakHis filename.
    Example: SOB_B_A-14-22549AB-40-001.png -> 14-22549AB
    """
    # Anchor magnification and sequence at the end. A generic non-greedy
    # numeric pattern incorrectly parsed thousands of patients as just "14".
    match = re.match(
        r"^SOB_[BM]_[A-Z]+-(?P<patient>.+?)-(?P<mag>40|100|200|400)"
        r"X?-(?P<sequence>\d+)\.[^.]+$",
        filename,
        flags=re.IGNORECASE,
    )
    if match:
        return match.group("patient")
    raise ValueError(f"Unrecognized BreakHis filename: {filename}")


def scan_breakhis(root_dir: str, magnification: str = "all") -> list[dict]:
    """
    Scan BreakHis directory and return list of image records.
    
    Supports multiple directory structures:
    1. classificacao_binaria/{magnification}/{benign|malignant}/*.png
    2. histology_slides/breast/{benign|malignant}/SOB/{subtype}/.../*.png
    3. {benign|malignant}/*.png (flat)
    
    Each record: {path, label, label_name, subtype, patient_id, magnification}
    """
    records = []
    root = Path(root_dir)
    
    # --- Strategy 1: classificacao_binaria structure ---
    # {root}/{magnification}/{class}/*.png
    # Check if root contains magnification subdirs like "200X", "40X", etc.
    mag_dirs = [d for d in root.iterdir() if d.is_dir() and re.match(r"\d+X$", d.name)] if root.exists() else []
    
    if mag_dirs:
        # This is the classificacao_binaria structure
        target_mags = mag_dirs if magnification == "all" else [root / magnification]
        
        for mag_dir in target_mags:
            if not mag_dir.exists():
                continue
            img_mag = mag_dir.name
            
            for class_name in ["benign", "malignant"]:
                class_dir = mag_dir / class_name
                if not class_dir.exists():
                    continue
                
                label = BREAKHIS_LABEL_MAP[class_name]
                
                for img_path in sorted(class_dir.rglob("*.png")):
                    fname = img_path.name
                    patient_id = extract_breakhis_patient_id(fname)
                    
                    # Try to infer subtype from filename
                    subtype = "unknown"
                    if "_B_A" in fname or "_A-" in fname:
                        subtype = "adenosis"
                    elif "_B_F" in fname or "_F-" in fname:
                        subtype = "fibroadenoma"
                    elif "_B_PT" in fname or "_PT-" in fname:
                        subtype = "phyllodes_tumor"
                    elif "_B_TA" in fname or "_TA-" in fname:
                        subtype = "tubular_adenoma"
                    elif "_M_DC" in fname or "_DC-" in fname:
                        subtype = "ductal_carcinoma"
                    elif "_M_LC" in fname or "_LC-" in fname:
                        subtype = "lobular_carcinoma"
                    elif "_M_MC" in fname or "_MC-" in fname:
                        subtype = "mucinous_carcinoma"
                    elif "_M_PC" in fname or "_PC-" in fname:
                        subtype = "papillary_carcinoma"
                    
                    records.append({
                        "path": str(img_path),
                        "label": label,
                        "label_name": class_name,
                        "subtype": subtype,
                        "patient_id": patient_id,
                        "magnification": img_mag,
                    })
        
        if records:
            return records
    
    # --- Strategy 2: histology_slides structure ---
    base = root / "histology_slides" / "breast"
    if not base.exists():
        base = root
        if not (base / "benign").exists() and not (base / "malignant").exists():
            return records
    
    for class_name in ["benign", "malignant"]:
        class_dir = base / class_name / "SOB"
        if not class_dir.exists():
            class_dir = base / class_name
            if not class_dir.exists():
                continue
        
        label = BREAKHIS_LABEL_MAP[class_name]
        
        for subtype_dir in sorted(class_dir.iterdir()):
            if not subtype_dir.is_dir():
                continue
            subtype = subtype_dir.name
            
            for img_path in sorted(subtype_dir.rglob("*.png")):
                fname = img_path.name
                patient_id = extract_breakhis_patient_id(fname)
                
                mag_match = re.search(r"(\d+X)", fname)
                img_mag = mag_match.group(1) if mag_match else "unknown"
                
                if magnification != "all" and img_mag != magnification:
                    continue
                
                records.append({
                    "path": str(img_path),
                    "label": label,
                    "label_name": class_name,
                    "subtype": subtype,
                    "patient_id": patient_id,
                    "magnification": img_mag,
                })
    
    return records


def scan_bach(root_dir: str) -> list[dict]:
    """
    Scan BACH directory and return list of image records.
    
    Each record: {path, label, label_name}
    """
    records = []
    base = Path(root_dir)
    
    for class_name, label in BACH_LABEL_MAP.items():
        class_dir = base / class_name
        if not class_dir.exists():
            continue
        
        for ext in ["*.png", "*.jpg", "*.jpeg", "*.tif", "*.tiff", "*.bmp"]:
            for img_path in sorted(class_dir.glob(ext)):
                records.append({
                    "path": str(img_path),
                    "label": label,
                    "label_name": class_name,
                })
    
    return records


def patient_level_split(
    records: list[dict],
    train_ratio: float = 0.7,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
) -> tuple[list[dict], list[dict], list[dict]]:
    """
    Split records by patient ID to prevent data leakage.
    
    All images from the same patient go into the same split.
    """
    assert abs(train_ratio + val_ratio + test_ratio - 1.0) < 1e-6
    
    # Group by patient
    patient_records = defaultdict(list)
    for r in records:
        patient_records[r["patient_id"]].append(r)
    
    patients = list(patient_records.keys())
    labels_per_patient = []
    for p in patients:
        # Use majority label for stratification hint
        lbls = [r["label"] for r in patient_records[p]]
        labels_per_patient.append(max(set(lbls), key=lbls.count))
    
    # First split: train vs (val+test)
    gss1 = GroupShuffleSplit(n_splits=1, test_size=val_ratio + test_ratio, random_state=seed)
    indices = list(range(len(patients)))
    groups = np.array(patients)
    
    train_idx, valtest_idx = next(gss1.split(indices, labels_per_patient, groups=groups))
    
    # Second split: val vs test
    valtest_patients = [patients[i] for i in valtest_idx]
    valtest_labels = [labels_per_patient[i] for i in valtest_idx]
    valtest_groups = np.array(valtest_patients)
    
    relative_test = test_ratio / (val_ratio + test_ratio)
    gss2 = GroupShuffleSplit(n_splits=1, test_size=relative_test, random_state=seed)
    vi2 = list(range(len(valtest_patients)))
    
    val_sub_idx, test_sub_idx = next(gss2.split(vi2, valtest_labels, groups=valtest_groups))
    
    train_patients = set(patients[i] for i in train_idx)
    val_patients = set(valtest_patients[i] for i in val_sub_idx)
    test_patients = set(valtest_patients[i] for i in test_sub_idx)
    
    train_records = [r for r in records if r["patient_id"] in train_patients]
    val_records = [r for r in records if r["patient_id"] in val_patients]
    test_records = [r for r in records if r["patient_id"] in test_patients]
    
    return train_records, val_records, test_records


def random_split(
    records: list[dict],
    train_ratio: float = 0.7,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
) -> tuple[list[dict], list[dict], list[dict]]:
    """Simple random split for datasets without patient IDs (e.g., BACH)."""
    rng = np.random.RandomState(seed)
    indices = rng.permutation(len(records))
    
    n_train = int(len(records) * train_ratio)
    n_val = int(len(records) * val_ratio)
    
    train_records = [records[i] for i in indices[:n_train]]
    val_records = [records[i] for i in indices[n_train:n_train + n_val]]
    test_records = [records[i] for i in indices[n_train + n_val:]]
    
    return train_records, val_records, test_records


def compute_dataset_statistics(records: list[dict]) -> dict:
    """Compute dataset statistics for display."""
    stats = {
        "total_images": len(records),
        "class_distribution": defaultdict(int),
        "subtypes": defaultdict(int),
        "magnifications": defaultdict(int),
        "patients": set(),
    }
    
    for r in records:
        stats["class_distribution"][r["label_name"]] += 1
        if "subtype" in r:
            stats["subtypes"][r["subtype"]] += 1
        if "magnification" in r:
            stats["magnifications"][r["magnification"]] += 1
        if "patient_id" in r:
            stats["patients"].add(r["patient_id"])
    
    stats["num_patients"] = len(stats["patients"])
    stats["class_distribution"] = dict(stats["class_distribution"])
    stats["subtypes"] = dict(stats["subtypes"])
    stats["magnifications"] = dict(stats["magnifications"])
    del stats["patients"]
    
    return stats


# --- PyTorch Dataset ---

class HistopathologyDataset(Dataset):
    """
    PyTorch Dataset for histopathology images.
    
    Loads images on-the-fly with configurable transforms.
    """

    def __init__(
        self,
        records: list[dict],
        image_size: int = 128,
        is_training: bool = False,
        augmentation_enabled: bool = True,
        augmentation_config: Optional[dict] = None,
    ):
        self.records = records
        self.image_size = image_size
        
        if is_training and augmentation_enabled:
            self.transform = get_train_transforms(image_size, augmentation_config)
        else:
            self.transform = get_eval_transforms(image_size)
    
    def __len__(self) -> int:
        return len(self.records)
    
    def __getitem__(self, idx: int) -> tuple:
        record = self.records[idx]
        
        # Load image
        img = Image.open(record["path"]).convert("RGB")
        img_np = np.array(img)
        
        # Apply transforms (albumentations returns dict)
        transformed = self.transform(image=img_np)
        img_tensor = transformed["image"]  # Already a torch tensor from ToTensorV2
        
        label = record["label"]
        
        return img_tensor, label
    
    def get_sample_images(self, n: int = 8) -> list[dict]:
        """Get N sample images for preview (without augmentation)."""
        eval_transform = get_eval_transforms(self.image_size)
        indices = np.random.choice(len(self.records), min(n, len(self.records)), replace=False)
        samples = []
        for idx in indices:
            record = self.records[idx]
            img = Image.open(record["path"]).convert("RGB")
            img_np = np.array(img)
            transformed = eval_transform(image=img_np)
            samples.append({
                "image": transformed["image"],
                "label": record["label"],
                "label_name": record["label_name"],
                "path": record["path"],
            })
        return samples


def save_split_info(
    split_dir: str,
    train_records: list[dict],
    val_records: list[dict],
    test_records: list[dict],
    config: dict,
) -> None:
    """Save split information for reproducibility."""
    Path(split_dir).mkdir(parents=True, exist_ok=True)
    
    info = {
        "config": config,
        "train": compute_dataset_statistics(train_records),
        "val": compute_dataset_statistics(val_records),
        "test": compute_dataset_statistics(test_records),
    }
    
    with open(Path(split_dir) / "split_info.json", "w") as f:
        json.dump(info, f, indent=2, default=str)
    
    # Save record paths for each split
    for name, recs in [("train", train_records), ("val", val_records), ("test", test_records)]:
        with open(Path(split_dir) / f"{name}_records.json", "w") as f:
            json.dump(recs, f, indent=2)
