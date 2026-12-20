"""Evaluation metrics: accuracy, quadratic weighted kappa, macro-F1, confusion matrix."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
)

from .data import CLASSES, FundusDataset
from .model import load_checkpoint


def compute_metrics(y_true, y_pred) -> dict:
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    report = classification_report(
        y_true, y_pred, labels=list(range(len(CLASSES))),
        target_names=CLASSES, output_dict=True, zero_division=0,
    )
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "quadratic_weighted_kappa": float(cohen_kappa_score(y_true, y_pred, weights="quadratic")),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "macro_precision": float(report["macro avg"]["precision"]),
        "macro_recall": float(report["macro avg"]["recall"]),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=list(range(len(CLASSES)))).tolist(),
        "per_class": {
            name: {
                "precision": float(report[name]["precision"]),
                "sensitivity": float(report[name]["recall"]),
                "f1": float(report[name]["f1-score"]),
                "support": int(report[name]["support"]),
            }
            for name in CLASSES
        },
    }


@torch.no_grad()
def evaluate_split(model, csv_path, batch_size: int = 32, device: str = "cpu") -> dict:
    ds = FundusDataset(csv_path, augment=False)
    loader = torch.utils.data.DataLoader(ds, batch_size=batch_size, shuffle=False)
    y_true, y_pred = [], []
    for x, y in loader:
        y_pred.extend(model(x.to(device)).argmax(1).cpu().tolist())
        y_true.extend(y.tolist())
    return compute_metrics(y_true, y_pred)


def main(argv=None):
    ap = argparse.ArgumentParser(description="Evaluate best.pt on the held-out test split")
    ap.add_argument("--splits", required=True, help="Folder containing test.csv")
    ap.add_argument("--out", required=True, help="Folder to write test_metrics.json")
    ap.add_argument("--checkpoint", default=None, help="Defaults to <out>/best.pt")
    args = ap.parse_args(argv)

    ckpt = args.checkpoint or str(Path(args.out) / "best.pt")
    model = load_checkpoint(ckpt)
    metrics = evaluate_split(model, Path(args.splits) / "test.csv")
    out_path = Path(args.out) / "test_metrics.json"
    out_path.write_text(json.dumps(metrics, indent=2))
    print(json.dumps({k: metrics[k] for k in
                      ("accuracy", "quadratic_weighted_kappa", "macro_f1")}, indent=2))
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
