"""Retina AI demo — Gradio UI.

Upload a retinal fundus photograph and get:
  * the predicted diabetic-retinopathy grade,
  * probability for each of the 5 grades,
  * a Grad-CAM overlay showing where the model looked.

Run:  python app.py            (http://127.0.0.1:7860)
Educational use only — not for medical diagnosis.
"""

from __future__ import annotations

import numpy as np
import gradio as gr

from retina.data import CLASSES, read_image
from retina.gradcam import gradcam
from retina.model import load_checkpoint

model = load_checkpoint()  # models/best.pt


def check_eye(path):
    if path is None:
        return "Please upload an eye photo.", None, None
    probs, overlay = gradcam(model, read_image(path))
    p = int(np.argmax(probs))
    result = "No retinopathy detected" if p == 0 else "Retinopathy detected: " + CLASSES[p]
    result += f"  (confidence {probs[p] * 100:.1f}%)"
    scores = {CLASSES[i]: float(probs[i]) for i in range(len(CLASSES))}
    return result, scores, np.asarray(overlay)


demo = gr.Interface(
    fn=check_eye,
    inputs=gr.Image(type="filepath", label="Upload fundus image"),
    outputs=[
        gr.Textbox(label="Result"),
        gr.Label(label="Score for each grade"),
        gr.Image(label="Where the model looked"),
    ],
    title="Diabetic Retinopathy Detection",
    description=(
        "College project. Upload a retinal fundus photograph to grade diabetic "
        "retinopathy (No DR / Mild / Moderate / Severe / Proliferative). "
        "For educational use only, not for medical diagnosis."
    ),
    flagging_mode="never",
)

if __name__ == "__main__":
    demo.launch()
