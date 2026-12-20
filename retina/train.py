"""Two-stage training, matching the original notebook run.

Stage 0 (5 epochs): backbone frozen, train only the classifier head.
Stage 1 (15 epochs): fine-tune the whole network at a lower learning rate.
Class-weighted cross-entropy counters the APTOS class imbalance
(1,796 No DR vs 177 Severe). Best checkpoint (by validation QWK) is saved
as best.pt, the latest as last.pt (resumable). History goes to history.json.

Usage (dataset = APTOS 2019 from Kaggle, splits made by retina.data):
    python -m retina.data  --csv data/train.csv --images data/train_images --out runs/exp1
    python -m retina.train --splits runs/exp1 --out runs/exp1
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import cohen_kappa_score, f1_score

from .data import CLASSES, FundusDataset
from .model import build_model


def class_weights(csv_path) -> torch.Tensor:
    import pandas as pd

    counts = pd.read_csv(csv_path)["diagnosis"].value_counts().sort_index()
    weights = 1.0 / counts.values.astype(np.float64)
    weights = weights / weights.sum() * len(CLASSES)
    return torch.tensor(weights, dtype=torch.float32)


@torch.no_grad()
def validate(model, loader, device):
    model.eval()
    y_true, y_pred = [], []
    for x, y in loader:
        y_pred.extend(model(x.to(device)).argmax(1).cpu().tolist())
        y_true.extend(y.tolist())
    return {
        "val_qwk": float(cohen_kappa_score(y_true, y_pred, weights="quadratic")),
        "val_macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
    }


def train(splits_dir, out_dir, stage0_epochs=5, stage1_epochs=15,
          batch_size=32, lr_head=1e-3, lr_full=1e-4, device=None, resume=True):
    splits_dir, out_dir = Path(splits_dir), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")

    train_ds = FundusDataset(splits_dir / "train.csv", augment=True)
    val_ds = FundusDataset(splits_dir / "val.csv", augment=False)
    train_loader = torch.utils.data.DataLoader(
        train_ds, batch_size=batch_size, shuffle=True, num_workers=2)
    val_loader = torch.utils.data.DataLoader(val_ds, batch_size=batch_size, shuffle=False)

    model = build_model(pretrained=True).to(device)
    history, best_qwk = [], -1.0

    last_path = out_dir / "last.pt"
    if resume and last_path.exists():
        ckpt = torch.load(last_path, map_location=device, weights_only=True)
        model.load_state_dict(ckpt["model"])
        best_qwk = ckpt.get("val_qwk", -1.0)
        print(f"Resumed from {last_path} (best val QWK {best_qwk:.3f})")

    criterion = nn.CrossEntropyLoss(
        weight=class_weights(splits_dir / "train.csv").to(device))

    stages = [(0, stage0_epochs, lr_head, True), (1, stage1_epochs, lr_full, False)]
    for stage, epochs, lr, freeze_backbone in stages:
        for p in model.features.parameters():
            p.requires_grad = not freeze_backbone
        params = [p for p in model.parameters() if p.requires_grad]
        optimiser = torch.optim.AdamW(params, lr=lr, weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimiser, T_max=epochs)

        for epoch in range(epochs):
            model.train()
            running, seen = 0.0, 0
            for x, y in train_loader:
                x, y = x.to(device), y.to(device)
                optimiser.zero_grad()
                loss = criterion(model(x), y)
                loss.backward()
                optimiser.step()
                running += loss.item() * len(x)
                seen += len(x)
            scheduler.step()

            metrics = validate(model, val_loader, device)
            entry = {"epoch": epoch, "stage": stage,
                     "train_loss": running / max(seen, 1), **metrics}
            history.append(entry)
            print(f"stage {stage} epoch {epoch}: loss {entry['train_loss']:.4f} "
                  f"val_qwk {metrics['val_qwk']:.4f} val_macro_f1 {metrics['val_macro_f1']:.4f}")

            torch.save({"model": model.state_dict(), "val_qwk": metrics["val_qwk"]}, last_path)
            if metrics["val_qwk"] > best_qwk:
                best_qwk = metrics["val_qwk"]
                torch.save({"model": model.state_dict(), "val_qwk": best_qwk},
                           out_dir / "best.pt")
            (out_dir / "history.json").write_text(json.dumps(history, indent=2))

    print(f"Done. Best val QWK {best_qwk:.4f}. Checkpoints in {out_dir}")
    return history


def main(argv=None):
    ap = argparse.ArgumentParser(description="Train the Retina AI model (two-stage)")
    ap.add_argument("--splits", required=True, help="Folder with train.csv/val.csv")
    ap.add_argument("--out", required=True, help="Output folder for checkpoints/history")
    ap.add_argument("--stage0-epochs", type=int, default=5)
    ap.add_argument("--stage1-epochs", type=int, default=15)
    ap.add_argument("--batch-size", type=int, default=32)
    args = ap.parse_args(argv)
    train(args.splits, args.out, args.stage0_epochs, args.stage1_epochs, args.batch_size)


if __name__ == "__main__":
    main()
