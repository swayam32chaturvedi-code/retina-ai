"""Retina AI API. Educational use only."""
import base64, io, os, sys, uuid
from functools import lru_cache
from pathlib import Path

import cv2
import httpx
import numpy as np
from fastapi import Depends, FastAPI, File, Header, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "ml"))
from retina.data import CLASSES  # noqa: E402

MAX_BYTES = 10 * 1024 * 1024
DISCLAIMER = "Educational use only. Not a medical diagnosis. See an eye specialist."
app = FastAPI(title="Retina AI")
app.add_middleware(CORSMiddleware, allow_origins=[os.getenv("FRONTEND_ORIGIN", "http://localhost:3000")],
                   allow_methods=["GET", "POST"], allow_headers=["Authorization", "Content-Type"])

def model_path():
    return Path(os.getenv("MODEL_PATH", ROOT / "models" / "best.pt"))

def supabase():
    url, key = os.getenv("SUPABASE_URL"), os.getenv("SUPABASE_ANON_KEY")
    return (url.rstrip("/"), key) if url and key else None

def current_user(authorization: str | None = Header(None)):
    """Verify the token with Supabase. Anonymous use needs an explicit opt-in."""
    cfg = supabase()
    if not cfg:
        if os.getenv("ALLOW_ANONYMOUS") == "true":
            return None
        raise HTTPException(503, "Authentication is not configured")
    if not authorization or not authorization.startswith("Bearer "):
        raise HTTPException(401, "Please sign in")
    r = httpx.get(f"{cfg[0]}/auth/v1/user", headers={"apikey": cfg[1], "Authorization": authorization}, timeout=10)
    if r.status_code != 200:
        raise HTTPException(401, "Invalid or expired session")
    return {"id": r.json()["id"], "headers": {"apikey": cfg[1], "Authorization": authorization}}

@lru_cache(maxsize=1)
def load_model():
    import torch
    from retina.model import build_model
    model = build_model(pretrained=False)
    model.load_state_dict(torch.load(model_path(), map_location="cpu", weights_only=True)["model"])
    return model.eval()

def get_model():
    if not model_path().is_file():
        raise HTTPException(503, "No trained model yet. Train in Colab and put best.pt in models/.")
    return load_model()

def read_upload(file: UploadFile):
    data = file.file.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES:
        raise HTTPException(413, "Image must be under 10 MB")
    try:
        img = Image.open(io.BytesIO(data))
        if img.format not in ("PNG", "JPEG") or img.width * img.height > 40_000_000:
            raise ValueError
        return np.array(img.convert("RGB"))
    except Exception:
        raise HTTPException(415, "Upload a valid PNG or JPEG image")

def infer(rgb):
    from retina.gradcam import gradcam
    probs, overlay = gradcam(get_model(), rgb)
    i = int(np.argmax(probs))
    return {"class_index": i, "label": CLASSES[i], "confidence": probs[i],
            "probabilities": dict(zip(CLASSES, probs)), "disclaimer": DISCLAIMER}, overlay

def png(rgb):
    return cv2.imencode(".png", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))[1].tobytes()

def save(user, rgb, result):
    url = supabase()[0]
    path = f"{user['id']}/{uuid.uuid4()}.png"
    up = httpx.post(f"{url}/storage/v1/object/retinas/{path}", content=png(rgb),
                    headers={**user["headers"], "Content-Type": "image/png"}, timeout=30)
    row = {k: result[k] for k in ("class_index", "label", "confidence", "probabilities")}
    ok = up.is_success and httpx.post(f"{url}/rest/v1/predictions", json={**row, "image_path": path},
                                      headers=user["headers"], timeout=10).is_success
    return bool(ok)

@app.get("/api/health")
def health():
    return {"status": "ok", "model_available": model_path().is_file(), "database_configured": bool(supabase())}

@app.get("/api/model-info")
def model_info():
    metrics = model_path().with_name("test_metrics.json")
    return {"architecture": "EfficientNetB0", "classes": CLASSES, "trained": model_path().is_file(),
            "test_metrics": __import__("json").loads(metrics.read_text()) if metrics.is_file() else None}

@app.post("/api/predict")
def predict(file: UploadFile = File(...), user=Depends(current_user)):
    rgb = read_upload(file)
    result, _ = infer(rgb)
    result["saved"] = save(user, rgb, result) if user else False
    return result

@app.post("/api/gradcam")
def gradcam_endpoint(file: UploadFile = File(...), user=Depends(current_user)):
    result, overlay = infer(read_upload(file))
    return {**result, "overlay_png_base64": base64.b64encode(png(overlay)).decode()}

@app.get("/api/history")
def history(user=Depends(current_user)):
    if not user:
        raise HTTPException(503, "History needs Supabase")
    r = httpx.get(f"{supabase()[0]}/rest/v1/predictions?select=*&order=created_at.desc&limit=50",
                  headers=user["headers"], timeout=10)
    if not r.is_success:
        raise HTTPException(502, "Could not read history")
    return r.json()
