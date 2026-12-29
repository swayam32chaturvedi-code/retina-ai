"""Retina AI web app. Run: python server.py  ->  http://127.0.0.1:8000"""
import base64, io, json
from pathlib import Path
import cv2, numpy as np, torch, uvicorn
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image
from retina.data import CLASSES, preprocess
from retina.gradcam import gradcam
from retina.model import build_model

HERE = Path(__file__).parent
app = FastAPI(title="Retina AI")
model = None
if (HERE / "best.pt").is_file():
    model = build_model(pretrained=False)
    model.load_state_dict(torch.load(HERE / "best.pt", map_location="cpu", weights_only=True)["model"])
    model.eval()

def b64(rgb):
    return base64.b64encode(cv2.imencode(".png", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))[1]).decode()

@app.get("/api/model-info")
def info():
    f = HERE / "test_metrics.json"
    return {"model_loaded": model is not None, "classes": CLASSES, "metrics": json.loads(f.read_text()) if f.is_file() else None}

@app.post("/api/analyze")
def analyze(file: UploadFile = File(...)):
    if model is None:
        raise HTTPException(503, "best.pt is missing. Put it next to server.py.")
    data = file.file.read(10 * 1024 * 1024 + 1)
    try:
        img = Image.open(io.BytesIO(data))
        if len(data) > 10 * 1024 * 1024 or img.format not in ("PNG", "JPEG") or img.width * img.height > 40_000_000:
            raise ValueError
        rgb = np.array(img.convert("RGB"))
    except Exception:
        raise HTTPException(415, "Upload a PNG or JPEG under 10 MB.")
    probs, overlay = gradcam(model, rgb)
    i = int(np.argmax(probs))
    return {"label": CLASSES[i], "index": i, "confidence": probs[i], "probabilities": probs,
            "input_png": b64(preprocess(rgb)), "overlay_png": b64(overlay)}

@app.get("/")
def home():
    return FileResponse(HERE / "static" / "index.html")

app.mount("/static", StaticFiles(directory=HERE / "static"), name="static")
if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8000)
