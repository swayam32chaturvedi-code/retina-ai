"""Image reading / preprocessing and dataset split utilities.

Preprocessing (rebuilt to match the original project):
  1. Load image as RGB.
  2. Trim black borders (fundus photos sit in a black frame).
  3. Centre-crop to a square (the circular retina fills the frame).
  4. Resize to IMAGE_SIZE x IMAGE_SIZE (320).
  5. Scale to [0, 1] and normalise with ImageNet mean/std.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image

CLASSES = ["No DR", "Mild", "Moderate", "Severe", "Proliferative DR"]
IMAGE_SIZE = 320
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def trim_black_borders(img: np.ndarray, tol: int = 12) -> np.ndarray:
    """Crop away near-black rows/columns around the fundus circle."""
    if img.ndim != 3:
        return img
    mask = img.max(axis=2) > tol
    if not mask.any():
        return img
    rows = np.where(mask.any(axis=1))[0]
    cols = np.where(mask.any(axis=0))[0]
    return img[rows[0] : rows[-1] + 1, cols[0] : cols[-1] + 1]


def centre_crop_square(img: np.ndarray) -> np.ndarray:
    h, w = img.shape[:2]
    side = min(h, w)
    top, left = (h - side) // 2, (w - side) // 2
    return img[top : top + side, left : left + side]


def read_image(source) -> np.ndarray:
    """Read a fundus image and return an HxWx3 uint8 RGB array, preprocessed
    geometrically (border trim + square crop + resize to IMAGE_SIZE).

    `source` may be a path, a PIL Image, or an HxWx3 numpy array.
    """
    if isinstance(source, np.ndarray):
        arr = source
        if arr.dtype != np.uint8:
            arr = (np.clip(arr, 0, 1) * 255).astype(np.uint8) if arr.max() <= 1 else arr.astype(np.uint8)
        img = Image.fromarray(arr[..., :3])
    elif isinstance(source, Image.Image):
        img = source.convert("RGB")
    else:
        img = Image.open(source).convert("RGB")

    arr = np.asarray(img)
    arr = trim_black_borders(arr)
    arr = centre_crop_square(arr)
    img = Image.fromarray(arr).resize((IMAGE_SIZE, IMAGE_SIZE), Image.BILINEAR)
    return np.asarray(img)


def to_tensor(image: np.ndarray) -> torch.Tensor:
    """HxWx3 uint8 array -> normalised 1x3xHxW float tensor."""
    x = image.astype(np.float32) / 255.0
    x = (x - IMAGENET_MEAN) / IMAGENET_STD
    return torch.from_numpy(x.transpose(2, 0, 1)).unsqueeze(0)


def preprocess(source) -> torch.Tensor:
    """Full pipeline: any image source -> model-ready 1x3x320x320 tensor."""
    return to_tensor(read_image(source))


# ---------------------------------------------------------------------------
# Dataset splits (used by retina.train / retina.evaluate)
# ---------------------------------------------------------------------------

def make_splits(csv_path, images_dir, out_dir, seed: int = 42) -> dict:
    """Stratified 70/15/15 train/val/test split of an APTOS-style CSV.

    The CSV must have `id_code` and `diagnosis` columns. Writes
    train.csv / val.csv / test.csv (with a resolved `path` column) and
    inspection.json into `out_dir`.
    """
    import pandas as pd
    from sklearn.model_selection import train_test_split

    images_dir, out_dir = Path(images_dir), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(csv_path)
    df["path"] = df["id_code"].apply(lambda c: str(images_dir / f"{c}.png"))
    df = df[df["path"].apply(lambda p: Path(p).exists())].reset_index(drop=True)

    train, rest = train_test_split(df, test_size=0.30, stratify=df["diagnosis"], random_state=seed)
    val, test = train_test_split(rest, test_size=0.50, stratify=rest["diagnosis"], random_state=seed)
    for name, part in [("train", train), ("val", val), ("test", test)]:
        part.to_csv(out_dir / f"{name}.csv", index=False)

    info = {
        "rows": int(len(df)),
        "used": int(len(df)),
        "train": int(len(train)),
        "val": int(len(val)),
        "test": int(len(test)),
        "class_counts": {CLASSES[k]: int(v) for k, v in df["diagnosis"].value_counts().sort_index().items()},
    }
    (out_dir / "inspection.json").write_text(json.dumps(info, indent=2))
    return info


class FundusDataset(torch.utils.data.Dataset):
    """Dataset over a split CSV with `path` and `diagnosis` columns."""

    def __init__(self, csv_path, augment: bool = False):
        import pandas as pd

        self.df = pd.read_csv(csv_path).reset_index(drop=True)
        self.augment = augment

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        row = self.df.iloc[i]
        img = read_image(row["path"])
        if self.augment:
            if np.random.rand() < 0.5:
                img = img[:, ::-1].copy()          # horizontal flip
            if np.random.rand() < 0.5:
                img = img[::-1].copy()             # vertical flip
            k = np.random.randint(0, 4)
            if k:
                img = np.rot90(img, k).copy()      # 90-degree rotations
            # mild brightness/contrast jitter
            img = np.clip(img.astype(np.float32) * np.random.uniform(0.85, 1.15)
                          + np.random.uniform(-10, 10), 0, 255).astype(np.uint8)
        return to_tensor(img)[0], int(row["diagnosis"])


def main(argv=None):
    ap = argparse.ArgumentParser(description="Create train/val/test splits from an APTOS CSV")
    ap.add_argument("--csv", required=True)
    ap.add_argument("--images", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    print(json.dumps(make_splits(args.csv, args.images, args.out), indent=2))


if __name__ == "__main__":
    main()
