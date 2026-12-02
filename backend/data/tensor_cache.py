"""In-memory uint8 tensor cache of the (train-split) generative training images.

The original loop decoded a 700×460 PNG and resized it for every sample of
every epoch, which made the GPU wait on the CPU. Generative training now uses a
one-off cache of antialiased 64×64 images (≈65 MB for the 5,310 train images)
that lives on the GPU, with random dihedral augmentation applied on-device.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Callable, Optional

import numpy as np
import torch
from PIL import Image


def _records_key(records: list[dict], size: int) -> str:
    digest = hashlib.sha1()
    digest.update(str(size).encode())
    for record in records:
        digest.update(record["path"].encode())
        digest.update(str(record["label"]).encode())
    return digest.hexdigest()[:16]


def load_resized(path: str, size: int) -> np.ndarray:
    """Antialiased resize (PIL's Lanczos downsampling avoids aliasing noise)."""
    image = Image.open(path).convert("RGB")
    return np.asarray(image.resize((size, size), Image.Resampling.LANCZOS), dtype=np.uint8)


def build_tensor_cache(
    records: list[dict],
    size: int,
    cache_dir: str | Path,
    progress: Optional[Callable[[int, int], None]] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return (images uint8 (N,3,H,W), labels int64 (N,)), cached on disk."""
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    key = _records_key(records, size)
    path = cache_dir / f"gen_cache_{size}_{key}.pt"
    if path.is_file():
        payload = torch.load(path, map_location="cpu", weights_only=True)
        return payload["images"], payload["labels"]
    images = np.empty((len(records), size, size, 3), dtype=np.uint8)
    for index, record in enumerate(records):
        images[index] = load_resized(record["path"], size)
        if progress and (index % 200 == 0 or index == len(records) - 1):
            progress(index + 1, len(records))
    tensor = torch.from_numpy(images).permute(0, 3, 1, 2).contiguous()
    labels = torch.tensor([int(r["label"]) for r in records], dtype=torch.long)
    torch.save({"images": tensor, "labels": labels}, path)
    with (cache_dir / f"gen_cache_{size}_{key}.json").open("w", encoding="utf-8") as handle:
        json.dump({"images": len(records), "size": size, "source": "train split"}, handle)
    return tensor, labels


def to_model_range(batch_u8: torch.Tensor) -> torch.Tensor:
    """uint8 [0,255] → float [-1,1]."""
    return batch_u8.float().div_(127.5).sub_(1.0)


def random_dihedral(batch: torch.Tensor) -> torch.Tensor:
    """Random flips / 90° rotations per sample — tissue has no canonical orientation."""
    flip_h = torch.rand(batch.shape[0], device=batch.device) < 0.5
    flip_v = torch.rand(batch.shape[0], device=batch.device) < 0.5
    rotate = torch.rand(batch.shape[0], device=batch.device) < 0.5
    batch = torch.where(flip_h[:, None, None, None], batch.flip(3), batch)
    batch = torch.where(flip_v[:, None, None, None], batch.flip(2), batch)
    if batch.shape[2] == batch.shape[3]:
        batch = torch.where(rotate[:, None, None, None], batch.transpose(2, 3), batch)
    return batch


class TensorBatches:
    """Shuffled mini-batches over an on-device tensor dataset."""

    def __init__(self, images: torch.Tensor, labels: torch.Tensor, batch_size: int,
                 device: torch.device, augment: bool = True, drop_last: bool = True):
        self.images = images.to(device)
        self.labels = labels.to(device)
        self.batch_size = batch_size
        self.device = device
        self.augment = augment
        self.drop_last = drop_last

    def __len__(self) -> int:
        n = len(self.images)
        return n // self.batch_size if self.drop_last else -(-n // self.batch_size)

    def __iter__(self):
        order = torch.randperm(len(self.images), device=self.device)
        for i in range(len(self)):
            index = order[i * self.batch_size:(i + 1) * self.batch_size]
            batch = to_model_range(self.images[index])
            if self.augment:
                batch = random_dihedral(batch)
            yield batch, self.labels[index]


# --- Classifier image cache -------------------------------------------------

def build_classifier_cache(
    records: list[dict], size: int, cache_dir: str | Path,
    progress: Optional[Callable[[int, int], None]] = None,
) -> np.ndarray:
    """Memory-mapped (N, size, size, 3) uint8 array of real images.

    Uses the same cv2 INTER_LINEAR resize as ``albumentations.Resize`` (the
    first step of every classifier transform), so cached and uncached
    pipelines produce identical tensors while skipping PNG decoding.
    """
    import cv2

    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    key = _records_key(records, size)
    path = cache_dir / f"cls_cache_{size}_{key}.u8"
    shape = (len(records), size, size, 3)
    done_marker = path.with_suffix(".done")
    if path.is_file() and done_marker.is_file():
        return np.memmap(path, dtype=np.uint8, mode="r", shape=shape)
    array = np.memmap(path, dtype=np.uint8, mode="w+", shape=shape)
    for index, record in enumerate(records):
        image = np.asarray(Image.open(record["path"]).convert("RGB"))
        array[index] = cv2.resize(image, (size, size), interpolation=cv2.INTER_LINEAR)
        if progress and (index % 250 == 0 or index == len(records) - 1):
            progress(index + 1, len(records))
    array.flush()
    done_marker.write_text(str(len(records)))
    return np.memmap(path, dtype=np.uint8, mode="r", shape=shape)


class CachedImageDataset(torch.utils.data.Dataset):
    """Dataset over a classifier cache with the standard albumentations transforms."""

    def __init__(self, records: list[dict], cache: np.ndarray, transform):
        self.records = records
        self.cache = cache
        self.transform = transform

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int):
        image = np.array(self.cache[index])
        return self.transform(image=image)["image"], int(self.records[index]["label"])
