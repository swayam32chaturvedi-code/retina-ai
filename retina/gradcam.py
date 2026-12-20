"""Grad-CAM: heatmap of where the model looked, overlaid on the fundus image."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from .data import CLASSES, to_tensor


def _jet_colormap(x: np.ndarray) -> np.ndarray:
    """Simple jet-like colormap: float [0,1] HxW -> uint8 HxWx3 (no matplotlib)."""
    x = np.clip(x, 0, 1)
    r = np.clip(1.5 - np.abs(4 * x - 3), 0, 1)
    g = np.clip(1.5 - np.abs(4 * x - 2), 0, 1)
    b = np.clip(1.5 - np.abs(4 * x - 1), 0, 1)
    return (np.stack([r, g, b], axis=-1) * 255).astype(np.uint8)


def gradcam(model, image: np.ndarray, target_class: int | None = None):
    """Run Grad-CAM on a preprocessed HxWx3 uint8 image (from read_image).

    Returns (probabilities, overlay):
      probabilities — np.array of 5 class probabilities
      overlay       — HxWx3 uint8 image, heatmap blended over the original
    """
    device = next(model.parameters()).device
    x = to_tensor(image).to(device)

    activations, gradients = {}, {}

    def fwd_hook(_m, _inp, out):
        activations["value"] = out
        out.register_hook(lambda g: gradients.__setitem__("value", g))

    # Last convolutional block of EfficientNet-B0
    handle = model.features[-1].register_forward_hook(fwd_hook)
    try:
        model.zero_grad()
        logits = model(x)
        probs = F.softmax(logits, dim=1)[0].detach().cpu().numpy()
        cls = int(np.argmax(probs)) if target_class is None else target_class
        logits[0, cls].backward()
    finally:
        handle.remove()

    act = activations["value"].detach()[0]          # Cxhxw
    grad = gradients["value"].detach()[0]           # Cxhxw
    weights = grad.mean(dim=(1, 2))                 # C
    cam = torch.relu((weights[:, None, None] * act).sum(dim=0)).cpu().numpy()
    if cam.max() > 0:
        cam = cam / cam.max()

    cam_img = Image.fromarray((cam * 255).astype(np.uint8)).resize(
        (image.shape[1], image.shape[0]), Image.BILINEAR
    )
    heat = _jet_colormap(np.asarray(cam_img, dtype=np.float32) / 255.0)
    overlay = (0.55 * image.astype(np.float32) + 0.45 * heat.astype(np.float32))
    return probs, np.clip(overlay, 0, 255).astype(np.uint8)
