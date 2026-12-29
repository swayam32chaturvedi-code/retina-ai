"""Two-stage transfer learning with resumable checkpoints. Run on a Colab GPU."""
import argparse, json, random
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from .data import class_weights
from .metrics import compute_metrics
from .model import Fundus, build_model

@torch.no_grad()
def predict(model, loader, device):
    model.eval()
    ys, ps = [], []
    for x, y in loader:
        ps += model(x.to(device)).argmax(1).cpu().tolist()
        ys += y.tolist()
    return ys, ps

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--batch", type=int, default=32)
    a = ap.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("No GPU. In Colab choose Runtime > Change runtime type > GPU.")
    random.seed(42); np.random.seed(42); torch.manual_seed(42)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    tr, va = (pd.read_csv(Path(a.splits) / f"{n}.csv") for n in ("train", "val"))
    tl = DataLoader(Fundus(tr, True), a.batch, shuffle=True, num_workers=2)
    vl = DataLoader(Fundus(va), a.batch, num_workers=2)
    model = build_model().cuda()
    loss_fn = torch.nn.CrossEntropyLoss(
        weight=torch.tensor(class_weights(tr.diagnosis), dtype=torch.float32).cuda())
    last = out / "last.pt"
    state = torch.load(last, weights_only=False) if last.exists() else None
    best, history = (state["best"], state["history"]) if state else (-1.0, [])
    if state:
        model.load_state_dict(state["model"])
    # (epochs, learning rate, backbone frozen)
    for stage, (epochs, lr, frozen) in enumerate([(5, 1e-3, True), (20, 1e-4, False)]):
        if state and stage < state["stage"]:
            continue
        for p in model.features.parameters():
            p.requires_grad = not frozen
        opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=1e-4)
        sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
        start, wait = 0, 0
        if state and stage == state["stage"]:
            opt.load_state_dict(state["opt"]); sch.load_state_dict(state["sch"])
            start, wait = state["epoch"] + 1, state["wait"]
        for epoch in range(start, epochs):
            if wait >= 5:
                break
            model.train()
            if frozen:
                model.features.eval()  # keep BatchNorm statistics fixed
            total = 0.0
            for x, y in tl:
                opt.zero_grad()
                loss = loss_fn(model(x.cuda()), y.cuda())
                loss.backward(); opt.step()
                total += loss.item() * len(y)
            sch.step()
            m = compute_metrics(*predict(model, vl, "cuda"))
            qwk = m["quadratic_weighted_kappa"]
            history.append({"stage": stage, "epoch": epoch, "train_loss": total / len(tr),
                            "val_qwk": qwk, "val_macro_f1": m["macro_f1"]})
            print(history[-1], flush=True)
            if qwk > best:
                best, wait = qwk, 0
                torch.save({"model": model.state_dict(), "val_qwk": best}, out / "best.pt")
            else:
                wait += 1
            torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sch": sch.state_dict(),
                        "stage": stage, "epoch": epoch, "wait": wait, "best": best,
                        "history": history}, last)
            (out / "history.json").write_text(json.dumps(history, indent=2))

if __name__ == "__main__":
    main()
