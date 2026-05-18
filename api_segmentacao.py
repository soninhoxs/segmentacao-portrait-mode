"""
API Flask — Segmentação de Pessoas (Portrait Mode)
Modelo: U-Net ResNet34 treinado no COCO val2017
"""

import io
import base64
import warnings
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import albumentations as A
from albumentations.pytorch import ToTensorV2
import segmentation_models_pytorch as smp
from flask import Flask, request, jsonify, render_template
from PIL import Image

warnings.filterwarnings("ignore", category=UserWarning)

# ── Configurações ──────────────────────────────────────────────────────────────
CHECKPOINT_PATH = Path("checkpoints/best_model.pth")
ENCODER_NAME    = "resnet34"
IMAGE_SIZE      = 256
DEVICE          = torch.device("cuda" if torch.cuda.is_available() else "cpu")

_IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
_IMAGENET_STD  = np.array([0.229, 0.224, 0.225], dtype=np.float32)

MAX_UPLOAD_MB = 16

# ── Carregar modelo ────────────────────────────────────────────────────────────
def load_model(weights_path: Path, device: torch.device) -> nn.Module:
    model = smp.Unet(
        encoder_name=ENCODER_NAME,
        encoder_weights=None,
        in_channels=3,
        classes=1,
        activation=None,
    )
    ckpt = torch.load(weights_path, map_location="cpu", weights_only=True)
    state = ckpt.get("model_state_dict", ckpt)
    model.load_state_dict(state)
    model.to(device)
    model.eval()
    return model


print(f"Carregando modelo de {CHECKPOINT_PATH} …")
model = load_model(CHECKPOINT_PATH, DEVICE)
print(f"Modelo pronto — Device: {DEVICE}")

# ── Pipeline de inferência ─────────────────────────────────────────────────────
_transform = A.Compose([
    A.LongestMaxSize(max_size=IMAGE_SIZE),
    A.PadIfNeeded(
        min_height=IMAGE_SIZE, min_width=IMAGE_SIZE,
        border_mode=cv2.BORDER_CONSTANT, value=0,
    ),
    A.Normalize(mean=_IMAGENET_MEAN.tolist(), std=_IMAGENET_STD.tolist()),
    ToTensorV2(),
])


@torch.inference_mode()
def predict_mask(image_rgb: np.ndarray, threshold: float = 0.5) -> np.ndarray:
    """Retorna máscara binária float32 (H, W) no tamanho original da imagem."""
    orig_h, orig_w = image_rgb.shape[:2]
    aug = _transform(image=image_rgb)
    tensor = aug["image"].unsqueeze(0).to(DEVICE)

    logits = model(tensor)                          # (1, 1, H, W)
    prob   = torch.sigmoid(logits).squeeze().cpu().numpy()   # (H, W) float32
    prob_resized = cv2.resize(prob, (orig_w, orig_h), interpolation=cv2.INTER_LINEAR)
    return (prob_resized > threshold).astype(np.float32)


def aplicar_portrait_mode(
    image: np.ndarray,
    mask: np.ndarray,
    blur_intensity: int = 51,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Retorna (portrait_rgb, mask_uint8).
    portrait_rgb : pessoa nítida, fundo com blur gaussiano
    mask_uint8   : máscara 0-255
    """
    if blur_intensity % 2 == 0:
        blur_intensity += 1
    blur_intensity = max(1, blur_intensity)

    if mask.ndim == 3:
        mask = mask[..., 0]

    mask_255 = (mask * 255).astype(np.uint8)
    mask_3ch = np.stack([mask] * 3, axis=-1).astype(np.float32)
    blurred  = cv2.GaussianBlur(image, (blur_intensity, blur_intensity), 0)
    result   = (image * mask_3ch + blurred * (1.0 - mask_3ch)).astype(np.uint8)
    return result, mask_255


def ndarray_to_b64(img_rgb: np.ndarray, fmt: str = "JPEG", quality: int = 90) -> str:
    """Converte numpy RGB → base64 para enviar ao browser."""
    pil = Image.fromarray(img_rgb)
    buf = io.BytesIO()
    pil.save(buf, format=fmt, quality=quality)
    return base64.b64encode(buf.getvalue()).decode("utf-8")


# ── Flask App ──────────────────────────────────────────────────────────────────
app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_MB * 1024 * 1024


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    if "image" not in request.files:
        return jsonify({"error": "Nenhuma imagem enviada."}), 400

    file = request.files["image"]
    if file.filename == "":
        return jsonify({"error": "Arquivo vazio."}), 400

    threshold      = float(request.form.get("threshold", 0.5))
    blur_intensity = int(request.form.get("blur_intensity", 51))

    try:
        raw_bytes = file.read()
        pil_img   = Image.open(io.BytesIO(raw_bytes)).convert("RGB")
        img_rgb   = np.array(pil_img)
    except Exception as e:
        return jsonify({"error": f"Erro ao abrir imagem: {e}"}), 400

    mask_np                  = predict_mask(img_rgb, threshold=threshold)
    portrait_rgb, mask_uint8 = aplicar_portrait_mode(img_rgb, mask_np, blur_intensity)

    contours, _ = cv2.findContours(mask_uint8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    img_contorno = img_rgb.copy()
    cv2.drawContours(img_contorno, contours, -1, (0, 255, 60), 3)

    mask_rgb = cv2.cvtColor(mask_uint8, cv2.COLOR_GRAY2RGB)

    coverage_pct = float(mask_np.mean() * 100)

    return jsonify({
        "original":  ndarray_to_b64(img_rgb),
        "mask":      ndarray_to_b64(mask_rgb),
        "contorno":  ndarray_to_b64(img_contorno),
        "portrait":  ndarray_to_b64(portrait_rgb),
        "coverage":  round(coverage_pct, 1),
        "width":     img_rgb.shape[1],
        "height":    img_rgb.shape[0],
    })


if __name__ == "__main__":
    print("\n" + "="*55)
    print("  Portrait Mode — Servidor de Segmentação")
    print("="*55)
    print(f"  Acesse: http://localhost:5000")
    print(f"  Device : {DEVICE}")
    print("="*55 + "\n")
    app.run(host="0.0.0.0", port=5000, debug=False)
