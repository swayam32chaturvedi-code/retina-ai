import argparse, json
from pathlib import Path
import pandas as pd
import torch
from torch.utils.data import DataLoader
from .metrics import compute_metrics
from .model import Fundus, build_model
from .train import predict

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    out = Path(a.out)
    model = build_model(pretrained=False)
    model.load_state_dict(torch.load(out / "best.pt", map_location=device, weights_only=True)["model"])
    test = pd.read_csv(Path(a.splits) / "test.csv")
    m = compute_metrics(*predict(model.to(device), DataLoader(Fundus(test), 32), device))
    (out / "test_metrics.json").write_text(json.dumps(m, indent=2))
    print(json.dumps(m, indent=2))
