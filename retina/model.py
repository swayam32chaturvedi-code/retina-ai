"""EfficientNet-B0 with a 5-class diabetic-retinopathy head."""

from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn
from torchvision.models import EfficientNet_B0_Weights, efficientnet_b0

from .data import CLASSES

DEFAULT_CHECKPOINT = Path(__file__).resolve().parent.parent / "models" / "best.pt"


def build_model(pretrained: bool = False, num_classes: int = len(CLASSES)) -> nn.Module:
    """Build EfficientNet-B0 with the classifier head replaced for DR grading.

    Matches the original project: `build_model(False)` = random-init backbone
    (weights then loaded from best.pt); `build_model(True)` = ImageNet weights
    for training.
    """
    weights = EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None
    model = efficientnet_b0(weights=weights)
    in_features = model.classifier[1].in_features
    model.classifier[1] = nn.Linear(in_features, num_classes)
    return model


def load_checkpoint(path=DEFAULT_CHECKPOINT, device: str = "cpu") -> nn.Module:
    """Load best.pt (dict with 'model' state_dict + 'val_qwk') into a model."""
    ckpt = torch.load(path, map_location=device, weights_only=True)
    state = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
    model = build_model(pretrained=False)
    model.load_state_dict(state)
    model.to(device).eval()
    return model
