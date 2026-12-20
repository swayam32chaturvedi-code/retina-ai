"""Export the trained model to ONNX (e.g. for a browser demo with onnxruntime-web).

    python -m retina.export_onnx [--checkpoint models/best.pt] [--out models/retina_ai.onnx]

Input:  float32 tensor 1x3x320x320, ImageNet-normalised (see retina.data.preprocess)
Output: raw logits for the 5 classes (apply softmax for probabilities)
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from .data import IMAGE_SIZE
from .model import DEFAULT_CHECKPOINT, load_checkpoint


def export(checkpoint=DEFAULT_CHECKPOINT, out=None) -> Path:
    out = Path(out) if out else Path(checkpoint).with_name("retina_ai.onnx")
    model = load_checkpoint(checkpoint)
    dummy = torch.zeros(1, 3, IMAGE_SIZE, IMAGE_SIZE)
    torch.onnx.export(
        model, dummy, str(out),
        input_names=["image"], output_names=["logits"],
        dynamic_axes={"image": {0: "batch"}, "logits": {0: "batch"}},
        opset_version=17, dynamo=False,
    )
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description="Export best.pt to ONNX")
    ap.add_argument("--checkpoint", default=str(DEFAULT_CHECKPOINT))
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)
    out = export(args.checkpoint, args.out)
    print(f"Wrote {out} ({out.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
