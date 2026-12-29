# Retina AI: diabetic retinopathy grading (educational project)

Classifies a retinal (fundus) photo into five grades: **No DR, Mild, Moderate, Severe, Proliferative DR**, and shows a Grad-CAM heatmap of where the model looked.
**Not a medical device. It must not be used to diagnose or treat anyone.**

## What is in this project
| Folder | Contents |
|---|---|
| `demo/` | The working web app (FastAPI + a single-page UI). Needs `best.pt` (see below). |
| `training/` | Training and evaluation code (PyTorch) and the Google Colab notebook. |
| `docs/` | Viva questions and answers. |
| `experimental/` | Backend and frontend designs that were written but not run end to end. |

## Dataset and method
- **Data:** APTOS 2019 Blindness Detection (Kaggle), 3,662 labelled fundus images.
- **Cleaning:** 158 exact duplicates (or duplicates with conflicting labels) removed, leaving 3,504 images.
- **Split:** stratified 70/15/15 with a fixed seed: 2,452 train, 526 validation, 526 test.
- **Classes in the 3,504 images:** No DR 1,796; Mild 338; Moderate 922; Severe 177; Proliferative DR 271.
- **Preprocessing:** crop the black border, resize to 224 px, local contrast enhancement.
- **Model:** EfficientNetB0 pretrained on ImageNet. Stage 1 trains the new head; stage 2 fine-tunes the whole network. Class-weighted loss, augmentation, early stopping. The checkpoint with the best validation quadratic weighted kappa was kept. Trained on a free Google Colab GPU.
- **Explainability:** Grad-CAM on the last convolutional layer.

## Results (526 held-out test images, evaluated once)
| Metric | Value |
|---|---|
| Accuracy | 0.831 |
| Macro precision / recall / F1 | 0.688 / 0.649 / 0.663 |
| Quadratic weighted kappa | 0.906 |

| Grade | Sensitivity | Precision | Test images |
|---|---|---|---|
| No DR | 0.98 | 0.97 | 270 |
| Mild | 0.57 | 0.59 | 51 |
| Moderate | 0.83 | 0.75 | 138 |
| Severe | 0.37 | 0.38 | 27 |
| Proliferative DR | 0.50 | 0.74 | 40 |

The full confusion matrix is in `demo/test_metrics.json` and in the app's Model performance tab.

## Run the demo
1. Copy the trained weights `best.pt` into `demo/` (next to `server.py`). It is not included because of its size.
2. In a terminal:
```bash
cd demo
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m uvicorn server:app --port 8765
```
3. Open http://127.0.0.1:8765

The app has a check-in page (new patient, or existing patient by ID), a patient details form, image analysis with a heatmap slider, a full explanatory report, and a model performance page.
Patient records are kept only in the browser (localStorage). The patient details do **not** affect the model's prediction; the model sees only the image.

## Retrain
Open `training/notebooks/RetinaAI_Colab.ipynb` in Google Colab with a GPU. It needs a Kaggle account that has accepted the APTOS competition rules.
Unit tests (data splitting, deduplication, class weights, preprocessing, metrics): `cd training/ml && python -m unittest discover -s tests`.

## Limitations
- Severe and Proliferative DR are rare in the data and are graded least reliably (sensitivity 0.37 and 0.50).
- APTOS has no patient IDs, so images of the same patient may appear in both training and test sets, which can inflate scores. Near-duplicates were not removed.
- One dataset, no external validation. Images are resized to 224 px, which loses fine lesion detail.
- Grad-CAM shows model attention, not confirmed lesions.
- The report text is general education, not personal medical advice.
