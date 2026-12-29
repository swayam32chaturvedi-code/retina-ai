import cv2
import numpy as np
from .data import preprocess
from .model import transforms

def gradcam(model, rgb, class_idx=None):
    """Return (probabilities, overlay). Model must be in eval mode."""
    img = preprocess(rgb)
    x = transforms()(image=img)["image"][None].to(next(model.parameters()).device)
    feats = model.features(x.requires_grad_(True))
    logits = model.classifier(model.avgpool(feats).flatten(1))
    idx = int(logits.argmax()) if class_idx is None else class_idx
    grad = __import__("torch").autograd.grad(logits[0, idx], feats)[0]
    cam = (grad.mean((2, 3), keepdim=True) * feats).sum(1).relu()[0].detach().cpu().numpy()
    cam = cv2.resize(cam / (cam.max() + 1e-8), img.shape[1::-1])
    heat = cv2.applyColorMap(np.uint8(255 * cam), cv2.COLORMAP_JET)[..., ::-1]
    return logits.softmax(1)[0].detach().cpu().tolist(), cv2.addWeighted(img, 0.6, heat.copy(), 0.4, 0)
