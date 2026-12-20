"""Smoke tests: model loads, preprocessing shapes, prediction sanity.

Run:  python -m pytest tests/ -q     (or: python tests/test_retina.py)
"""

import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from retina.data import CLASSES, IMAGE_SIZE, preprocess, read_image, to_tensor
from retina.gradcam import gradcam
from retina.model import build_model, load_checkpoint
from retina.predict import predict


def synthetic_fundus(size=512):
    """Orange disc (retina) on black background, like a fundus photo."""
    yy, xx = np.mgrid[0:size, 0:size]
    disc = (yy - size / 2) ** 2 + (xx - size / 2) ** 2 < (size * 0.42) ** 2
    img = np.zeros((size, size, 3), dtype=np.uint8)
    img[disc] = [205, 110, 45]
    img[(yy - size / 2) ** 2 + (xx - size * 0.68) ** 2 < (size * 0.07) ** 2] = [240, 210, 150]
    return img


def test_preprocessing_shape():
    img = read_image(synthetic_fundus())
    assert img.shape == (IMAGE_SIZE, IMAGE_SIZE, 3)
    assert img.dtype == np.uint8
    tensor = preprocess(synthetic_fundus())
    assert tensor.shape == (1, 3, IMAGE_SIZE, IMAGE_SIZE)
    assert to_tensor(img).shape == tensor.shape


def test_model_forward_shape():
    model = build_model(pretrained=False).eval()
    with torch.no_grad():
        out = model(torch.zeros(2, 3, IMAGE_SIZE, IMAGE_SIZE))
    assert out.shape == (2, len(CLASSES))


def test_checkpoint_loads_and_predicts():
    model = load_checkpoint()
    result = predict(model, read_image(synthetic_fundus()))
    probs = list(result["probabilities"].values())
    assert result["predicted_class"] in CLASSES
    assert abs(sum(probs) - 1.0) < 1e-5
    assert all(0.0 <= p <= 1.0 for p in probs)
    assert result["confidence"] == max(probs)


def test_gradcam_overlay():
    model = load_checkpoint()
    img = read_image(synthetic_fundus())
    probs, overlay = gradcam(model, img)
    assert probs.shape == (len(CLASSES),)
    assert abs(probs.sum() - 1.0) < 1e-5
    assert overlay.shape == img.shape
    assert overlay.dtype == np.uint8


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"PASS {name}")
    print("All tests passed.")
