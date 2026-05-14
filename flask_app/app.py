"""
Flask backend for CycleGAN Face ↔ Sketch converter.
Run: python app.py
"""

import os
import io
import uuid
import time
import base64
import logging
from pathlib import Path

import numpy as np
from PIL import Image

import torch
import torch.nn as nn
import torchvision.transforms as T

from flask import (Flask, render_template, request,
                   jsonify, send_from_directory)
from flask_cors import CORS

# ─── Logging ──────────────────────────────────────────────────────────────────
logging.basicConfig(level=logging.INFO,
                    format="[%(asctime)s] %(levelname)s %(message)s",
                    datefmt="%H:%M:%S")
log = logging.getLogger(__name__)

# ─── App Setup ────────────────────────────────────────────────────────────────
BASE_DIR    = Path(__file__).parent
UPLOAD_DIR  = BASE_DIR / "static" / "uploads"
RESULT_DIR  = BASE_DIR / "static" / "results"
WEIGHTS_DIR = BASE_DIR / "weights"

for d in [UPLOAD_DIR, RESULT_DIR, WEIGHTS_DIR]:
    d.mkdir(parents=True, exist_ok=True)

app = Flask(__name__)
CORS(app)
app.config["MAX_CONTENT_LENGTH"] = 16 * 1024 * 1024  # 16 MB max upload

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
log.info(f"Using device: {DEVICE}")


# ─── Model Definition (must match training) ───────────────────────────────────
class ResidualBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.block = nn.Sequential(
            nn.ReflectionPad2d(1),
            nn.Conv2d(channels, channels, 3),
            nn.InstanceNorm2d(channels),
            nn.ReLU(inplace=True),
            nn.ReflectionPad2d(1),
            nn.Conv2d(channels, channels, 3),
            nn.InstanceNorm2d(channels),
        )
    def forward(self, x):
        return x + self.block(x)


class Generator(nn.Module):
    def __init__(self, in_ch=3, out_ch=3, n_filters=64, n_residuals=9):
        super().__init__()
        model = [
            nn.ReflectionPad2d(3),
            nn.Conv2d(in_ch, n_filters, 7),
            nn.InstanceNorm2d(n_filters),
            nn.ReLU(inplace=True),
        ]
        for i in range(2):
            mult = 2 ** i
            model += [
                nn.Conv2d(n_filters * mult, n_filters * mult * 2, 3, 2, 1),
                nn.InstanceNorm2d(n_filters * mult * 2),
                nn.ReLU(inplace=True),
            ]
        for _ in range(n_residuals):
            model += [ResidualBlock(n_filters * 4)]
        for i in range(2):
            mult = 2 ** (2 - i)
            model += [
                nn.ConvTranspose2d(n_filters * mult, n_filters * mult // 2,
                                   3, 2, 1, output_padding=1),
                nn.InstanceNorm2d(n_filters * mult // 2),
                nn.ReLU(inplace=True),
            ]
        model += [
            nn.ReflectionPad2d(3),
            nn.Conv2d(n_filters, out_ch, 7),
            nn.Tanh(),
        ]
        self.model = nn.Sequential(*model)

    def forward(self, x):
        return self.model(x)


# ─── Model Manager ────────────────────────────────────────────────────────────
class ModelManager:
    def __init__(self):
        self.G_AB = None   # face  → sketch
        self.G_BA = None   # sketch → face
        self.loaded = False

    def load(self, weights_dir: Path):
        ab_path = weights_dir / "G_AB_final.pth"
        ba_path = weights_dir / "G_BA_final.pth"

        if not ab_path.exists() or not ba_path.exists():
            log.warning("Weight files not found — running in DEMO mode.")
            return False

        self.G_AB = Generator().to(DEVICE)
        self.G_BA = Generator().to(DEVICE)
        self.G_AB.load_state_dict(
            torch.load(ab_path, map_location=DEVICE, weights_only=False))
        self.G_BA.load_state_dict(
            torch.load(ba_path, map_location=DEVICE, weights_only=False))
        self.G_AB.eval()
        self.G_BA.eval()
        self.loaded = True
        log.info("✅ Models loaded successfully.")
        return True

    def is_ready(self):
        return self.loaded


manager = ModelManager()
manager.load(WEIGHTS_DIR)


# ─── Image Transform ──────────────────────────────────────────────────────────
IMG_TRANSFORM = T.Compose([
    T.Resize((256, 256), T.InterpolationMode.BICUBIC),
    T.ToTensor(),
    T.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
])

def tensor_to_pil(t: torch.Tensor) -> Image.Image:
    """Convert model output tensor [-1,1] → PIL Image."""
    t = t.squeeze(0).cpu().detach()
    t = (t * 0.5 + 0.5).clamp(0, 1)
    return T.ToPILImage()(t)


# ─── Auto-Detection Logic ─────────────────────────────────────────────────────
def detect_domain(img: Image.Image) -> str:
    """
    Heuristically decide if the image is a SKETCH or a REAL FACE.

    Sketches characteristics:
    - High average brightness (mostly white/light background)
    - Low colour saturation (grayscale or near-grayscale)
    - High edge density relative to non-edge pixels

    Returns: "sketch" or "face"
    """
    rgb  = img.convert("RGB").resize((128, 128))
    arr  = np.array(rgb, dtype=np.float32) / 255.0

    # 1. Saturation: real photos are colourful; sketches are ~grey
    r, g, b = arr[..., 0], arr[..., 1], arr[..., 2]
    max_c = arr.max(axis=2)
    min_c = arr.min(axis=2)
    chroma = (max_c - min_c).mean()   # 0 = greyscale, >0 = colour

    # 2. Brightness: sketches tend to be bright (white paper)
    brightness = arr.mean()

    # 3. Edge density: sketches have sparse distinct edges
    gray = 0.299 * r + 0.587 * g + 0.114 * b
    # Simple Sobel-like gradient
    dx = np.abs(gray[:, 1:] - gray[:, :-1]).mean()
    dy = np.abs(gray[1:, :] - gray[:-1, :]).mean()
    edge_density = (dx + dy) / 2.0

    log.info(f"Detect → chroma={chroma:.3f}  bright={brightness:.3f}  "
             f"edge={edge_density:.4f}")

    # Decision: low saturation + high brightness → sketch
    sketch_score = (1 - chroma * 5) + brightness * 0.5
    face_score   = chroma * 8 + (1 - brightness) * 0.3

    domain = "sketch" if sketch_score > face_score else "face"
    log.info(f"  sketch_score={sketch_score:.3f}  face_score={face_score:.3f} → {domain}")
    return domain


# ─── Inference ────────────────────────────────────────────────────────────────
def run_inference(img: Image.Image, source_domain: str) -> Image.Image:
    """
    Convert image based on detected domain.
    source_domain: "sketch" → use G_BA (sketch→face)
                   "face"   → use G_AB (face→sketch)
    """
    if not manager.is_ready():
        # Demo mode: return a placeholder with text
        result = img.convert("RGB").resize((256, 256))
        return result

    tensor = IMG_TRANSFORM(img.convert("RGB")).unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        if source_domain == "sketch":
            out = manager.G_BA(tensor)   # sketch → face
        else:
            out = manager.G_AB(tensor)   # face   → sketch
    return tensor_to_pil(out)


def pil_to_base64(img: Image.Image, fmt="PNG") -> str:
    buf = io.BytesIO()
    img.save(buf, format=fmt)
    return base64.b64encode(buf.getvalue()).decode("utf-8")


# ─── Routes ───────────────────────────────────────────────────────────────────
@app.route("/")
def index():
    return render_template("index.html",
                           model_ready=manager.is_ready(),
                           device=str(DEVICE))


@app.route("/api/status")
def status():
    return jsonify({
        "model_ready": manager.is_ready(),
        "device": str(DEVICE),
    })


@app.route("/api/convert", methods=["POST"])
def convert():
    t0 = time.time()

    # ── Get image from request ─────────────────────────────────────────────
    if "file" in request.files:
        f = request.files["file"]
        if not f.filename:
            return jsonify({"error": "No file selected"}), 400
        try:
            img = Image.open(f.stream).convert("RGB")
        except Exception as e:
            return jsonify({"error": f"Invalid image: {e}"}), 400

    elif request.is_json and "image_b64" in request.json:
        try:
            data = request.json["image_b64"]
            # Strip data URL prefix if present
            if "," in data:
                data = data.split(",", 1)[1]
            img = Image.open(io.BytesIO(base64.b64decode(data))).convert("RGB")
        except Exception as e:
            return jsonify({"error": f"Invalid base64 image: {e}"}), 400
    else:
        return jsonify({"error": "No image provided. Use multipart 'file' or JSON 'image_b64'"}), 400

    # ── Auto-detect domain ────────────────────────────────────────────────
    forced_domain = request.form.get("domain") or (
        request.json.get("domain") if request.is_json else None)

    if forced_domain in ("sketch", "face"):
        source_domain = forced_domain
        detection_method = "manual"
    else:
        source_domain = detect_domain(img)
        detection_method = "auto"

    target_domain = "face" if source_domain == "sketch" else "sketch"

    # ── Run inference ─────────────────────────────────────────────────────
    result_img = run_inference(img, source_domain)
    elapsed    = time.time() - t0

    # ── Encode both images ────────────────────────────────────────────────
    input_b64  = pil_to_base64(img.resize((256, 256)))
    result_b64 = pil_to_base64(result_img)

    return jsonify({
        "input_b64":         input_b64,
        "result_b64":        result_b64,
        "source_domain":     source_domain,
        "target_domain":     target_domain,
        "detection_method":  detection_method,
        "inference_time_ms": round(elapsed * 1000, 1),
        "model_ready":       manager.is_ready(),
    })


@app.route("/api/reload_weights", methods=["POST"])
def reload_weights():
    ok = manager.load(WEIGHTS_DIR)
    return jsonify({"success": ok, "model_ready": manager.is_ready()})


@app.errorhandler(413)
def too_large(_):
    return jsonify({"error": "File too large (max 16 MB)"}), 413


if __name__ == "__main__":
    log.info("=" * 60)
    log.info("  CycleGAN Face ↔ Sketch  —  Flask Server")
    log.info(f"  Model ready: {manager.is_ready()}")
    log.info(f"  Device:      {DEVICE}")
    log.info("  Place weights in ./weights/G_AB_final.pth & G_BA_final.pth")
    log.info("=" * 60)
    app.run(host="0.0.0.0", port=5000, debug=False)