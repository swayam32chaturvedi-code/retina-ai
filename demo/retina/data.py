"""Inspection, preprocessing, leakage-aware splits. No torch dependency."""
import argparse, hashlib, json
from pathlib import Path
import cv2
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

CLASSES = ["No DR", "Mild", "Moderate", "Severe", "Proliferative DR"]

def load_labels(csv_path, image_dir):
    df = pd.read_csv(csv_path)
    if not {"id_code", "diagnosis"} <= set(df.columns):
        raise ValueError("CSV needs id_code and diagnosis columns")
    if not df.diagnosis.isin(range(5)).all():
        raise ValueError("diagnosis must be 0-4")
    df["path"] = [str(Path(image_dir) / f"{i}.png") for i in df.id_code]
    missing = [p for p in df.path if not Path(p).is_file()]
    if missing:
        raise FileNotFoundError(f"{len(missing)} images missing, e.g. {missing[0]}")
    return df

def deduplicate(df):
    """Drop byte-identical copies; drop whole groups whose labels conflict."""
    df = df.assign(md5=[hashlib.md5(Path(p).read_bytes()).hexdigest() for p in df.path])
    conflict = df.groupby("md5").diagnosis.transform("nunique") > 1
    return df[~conflict].drop_duplicates("md5").reset_index(drop=True)

def split(df, seed=42):
    """Stratified 70/15/15."""
    train, rest = train_test_split(df, test_size=0.30, stratify=df.diagnosis, random_state=seed)
    val, test = train_test_split(rest, test_size=0.50, stratify=rest.diagnosis, random_state=seed)
    return {"train": train, "val": val, "test": test}

def class_weights(labels):
    """Square-root inverse frequency, mean 1."""
    counts = np.bincount(labels, minlength=5)
    if (counts == 0).any():
        raise ValueError("Every class needs at least one training image")
    w = np.sqrt(counts.sum() / counts)
    return w / w.mean()

def preprocess(rgb, size=224):
    """Crop black border, resize, enhance local contrast. Shared by training and inference."""
    mask = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY) > 7
    if mask.any():
        ys, xs = np.where(mask)
        rgb = rgb[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    rgb = cv2.resize(rgb, (size, size), interpolation=cv2.INTER_AREA)
    return cv2.addWeighted(rgb, 4, cv2.GaussianBlur(rgb, (0, 0), size / 30), -4, 128)

def read_image(path):
    bgr = cv2.imread(str(path))
    if bgr is None:
        raise ValueError(f"Unreadable image: {path}")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--images", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    raw = load_labels(a.csv, a.images)
    df = deduplicate(raw)
    report = {"rows": len(raw), "used": len(df),
              "class_counts": {CLASSES[i]: int((df.diagnosis == i).sum()) for i in range(5)}}
    for name, part in split(df).items():
        part.to_csv(out / f"{name}.csv", index=False)
        report[name] = len(part)
    (out / "inspection.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
