"""Predict the diabetic-retinopathy grade of a single fundus image.

CLI:
    python -m retina.predict path/to/fundus.png [--checkpoint models/best.pt]
Prints a JSON result.
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import torch
import torch.nn.functional as F

from .data import CLASSES, read_image, to_tensor
from .model import DEFAULT_CHECKPOINT, load_checkpoint


@torch.no_grad()
def predict(model, image: np.ndarray) -> dict:
    """image: HxWx3 uint8 array from retina.data.read_image."""
    device = next(model.parameters()).device
    logits = model(to_tensor(image).to(device))
    probs = F.softmax(logits, dim=1)[0].cpu().numpy()
    idx = int(np.argmax(probs))
    return {
        "predicted_class": CLASSES[idx],
        "predicted_index": idx,
        "confidence": float(probs[idx]),
        "probabilities": {CLASSES[i]: float(probs[i]) for i in range(len(CLASSES))},
    }


def predict_file(path, checkpoint=DEFAULT_CHECKPOINT) -> dict:
    model = load_checkpoint(checkpoint)
    result = predict(model, read_image(path))
    result["image"] = str(path)
    result["disclaimer"] = "Educational use only — not a medical diagnosis."
    return result


def main(argv=None):
    ap = argparse.ArgumentParser(description="Grade a fundus image for diabetic retinopathy")
    ap.add_argument("image", help="Path to a fundus photograph (png/jpg)")
    ap.add_argument("--checkpoint", default=str(DEFAULT_CHECKPOINT))
    args = ap.parse_args(argv)
    print(json.dumps(predict_file(args.image, args.checkpoint), indent=2))


if __name__ == "__main__":
    main()
