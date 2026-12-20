# Retina AI — Diabetic Retinopathy Detection

A deep-learning classifier that grades retinal fundus photographs into five
diabetic-retinopathy (DR) severity classes, with Grad-CAM heatmaps showing
where the model looked.

> **Educational use only.** This is a college project, not a medical device.
> It must not be used for diagnosis or treatment decisions.

![Grad-CAM example](examples/gradcam_side_by_side.png)
*Left: fundus image. Right: Grad-CAM overlay. Predicted: No DR (99.5%).*

## Model

- **Architecture:** EfficientNet-B0 (torchvision), classifier head replaced
  with a 5-class linear layer (~4.06M parameters)
- **Classes:** No DR · Mild · Moderate · Severe · Proliferative DR
- **Dataset:** [APTOS 2019 Blindness Detection](https://www.kaggle.com/competitions/aptos2019-blindness-detection)
  (Kaggle) — 3,662 images, 3,504 used after cleaning, stratified split
  2,452 train / 526 val / 526 test
- **Preprocessing:** black-border trim → centre square crop → resize 320×320 →
  ImageNet normalisation
- **Training:** two stages — 5 epochs training only the head (backbone frozen),
  then 15 epochs fine-tuning the whole network; class-weighted cross-entropy
  for the heavy class imbalance (1,796 No DR vs 177 Severe); best checkpoint
  selected by validation quadratic weighted kappa (0.914)

## Test results (held-out test set, 526 images)

| Metric | Value |
|---|---|
| Accuracy | **83.1%** |
| Quadratic weighted kappa | **0.906** |
| Macro F1 | 0.663 |

| Class | Precision | Sensitivity | F1 | Support |
|---|---|---|---|---|
| No DR | 0.967 | 0.978 | 0.972 | 270 |
| Mild | 0.592 | 0.569 | 0.580 | 51 |
| Moderate | 0.755 | 0.826 | 0.789 | 138 |
| Severe | 0.385 | 0.370 | 0.377 | 27 |
| Proliferative DR | 0.741 | 0.500 | 0.597 | 40 |

Full numbers in [`test_metrics.json`](test_metrics.json); training history in
[`history.json`](history.json).

## Quick start

```bash
pip install -r requirements.txt
# place the trained weights at models/best.pt (included in the release zip)
```

### Demo (Gradio UI)

```bash
python app.py          # then open http://127.0.0.1:7860
```

Upload a fundus image → predicted grade, per-class probabilities, and a
Grad-CAM overlay.

### CLI prediction

```bash
python -m retina.predict examples/sample_fundus.png
```

```json
{
  "predicted_class": "No DR",
  "confidence": 0.995,
  "probabilities": { "No DR": 0.995, "Mild": 0.003, "...": "..." }
}
```

### ONNX export (e.g. for a browser demo)

`models/retina_ai.onnx` is included (input `1×3×320×320` ImageNet-normalised
float tensor → 5 raw logits; apply softmax for probabilities). Regenerate with:

```bash
python -m retina.export_onnx
```

### Retrain

Download APTOS 2019 from Kaggle, then:

```bash
python -m retina.data  --csv data/train.csv --images data/train_images --out runs/exp1
python -m retina.train --splits runs/exp1 --out runs/exp1     # resumes from last.pt if present
python -m retina.evaluate --splits runs/exp1 --out runs/exp1  # writes test_metrics.json
```

### Tests

```bash
python -m pytest tests/ -q
```

## Project structure

```
retina/
  data.py        preprocessing, splits, dataset
  model.py       EfficientNet-B0 builder + checkpoint loading
  predict.py     single-image prediction + CLI
  gradcam.py     Grad-CAM heatmaps
  evaluate.py    accuracy / QWK / macro-F1 / confusion matrix
  train.py       two-stage training loop
  export_onnx.py ONNX export
app.py           Gradio demo
models/          best.pt (PyTorch weights), retina_ai.onnx
examples/        sample fundus image + Grad-CAM outputs
tests/           smoke tests
```

## Limitations

- **Severe DR is the weak spot** (F1 0.38, sensitivity 37%): only 177 training
  images, and it is often confused with Moderate/Proliferative. More data,
  oversampling, or ordinal-regression losses would help.
- Trained on a single dataset (APTOS, one camera/population mix); performance
  on images from other cameras or clinics is unverified.
- The model grades the image it is given — poor-quality, non-fundus, or
  heavily cropped images can produce confident but meaningless outputs.
- Grad-CAM shows correlation, not clinical reasoning.
- **Not for medical use.** Any real screening needs validated models,
  regulatory approval, and clinician oversight.
