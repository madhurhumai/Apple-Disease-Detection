"""
Predict Route - Apple Leaf Disease Classification
===================================================
Real EfficientNet-B0 inference ONLY. No fallback, no color heuristics.

If trained weights are not found, the endpoint returns a 503 error
telling the user to run train_classifier.py first.

Classes (alphabetical — matches ImageFolder order):
    0 = Apple Scab
    1 = Black Rot
    2 = Cedar Apple Rust
    3 = Healthy
"""

import io
import os
import logging
import numpy as np
from PIL import Image

import torch
import torch.nn as nn
import torch.nn.functional as F
import timm
from torchvision import transforms
from fastapi import APIRouter, UploadFile, File, HTTPException

logger = logging.getLogger(__name__)

router = APIRouter()

# ─────────────────────────────────────────────────────────────────────────────
#  CONFIG — exactly 4 classes
# ─────────────────────────────────────────────────────────────────────────────
CLASS_NAMES = [
    "Apple Scab",
    "Black Rot",
    "Cedar Apple Rust",
    "Healthy",
]
NUM_CLASSES = len(CLASS_NAMES)

LOW_CONFIDENCE_THRESHOLD = 70.0  # percent — below this → show warning

# Disease information
DISEASE_INFO = {
    "Healthy": {
        "description": "The leaf appears healthy with no visible signs of disease.",
        "treatment": "No treatment needed. Continue regular maintenance and monitoring.",
        "color": "#22c55e",
    },
    "Apple Scab": {
        "description": "Fungal disease caused by Venturia inaequalis. Dark, olive-green to brown lesions appear on leaves.",
        "treatment": "Apply fungicides containing captan or myclobutanil. Remove fallen leaves to reduce inoculum.",
        "color": "#854d0e",
    },
    "Black Rot": {
        "description": "Caused by Botryosphaeria obtusa. Brown lesions with concentric rings develop on leaves.",
        "treatment": "Prune dead wood, apply fungicide during growing season. Remove mummified fruits.",
        "color": "#1c1917",
    },
    "Cedar Apple Rust": {
        "description": "Caused by Gymnosporangium juniperi-virginianae. Yellow-orange spots appear on upper leaf surface.",
        "treatment": "Apply fungicide in spring. Remove nearby cedar/juniper trees if possible.",
        "color": "#ea580c",
    },
}


# ─────────────────────────────────────────────────────────────────────────────
#  MODEL ARCHITECTURE — must match train_classifier.py exactly
# ─────────────────────────────────────────────────────────────────────────────
class AppleDiseaseClassifier(nn.Module):
    """EfficientNet-B0 backbone + custom classifier head."""

    def __init__(self, num_classes: int = NUM_CLASSES):
        super().__init__()
        self.backbone = timm.create_model(
            "efficientnet_b0", pretrained=False, num_classes=0
        )
        feat_dim = self.backbone.num_features  # 1280

        self.classifier = nn.Sequential(
            nn.Dropout(p=0.4),
            nn.Linear(feat_dim, 512),
            nn.ReLU(inplace=True),
            nn.BatchNorm1d(512),
            nn.Dropout(p=0.3),
            nn.Linear(512, 128),
            nn.ReLU(inplace=True),
            nn.Linear(128, num_classes),
        )

    def forward(self, x):
        return self.classifier(self.backbone(x))


# ─────────────────────────────────────────────────────────────────────────────
#  IMAGE TRANSFORM — must match training val_transform
# ─────────────────────────────────────────────────────────────────────────────
inference_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225],
    ),
])


# ─────────────────────────────────────────────────────────────────────────────
#  LOAD MODEL — hard fail without trained weights
# ─────────────────────────────────────────────────────────────────────────────
device = torch.device("cuda" if torch.cuda.is_available()
                      else "mps" if hasattr(torch.backends, "mps") and torch.backends.mps.is_available()
                      else "cpu")

MODELS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(__file__))), "Models")
WEIGHTS_PATH = os.path.join(MODELS_DIR, "efficientnet_apple.pth")

model = None
weights_loaded = False

if os.path.exists(WEIGHTS_PATH):
    try:
        model = AppleDiseaseClassifier(num_classes=NUM_CLASSES)
        state_dict = torch.load(WEIGHTS_PATH, map_location=device, weights_only=True)
        model.load_state_dict(state_dict)
        model.to(device)
        model.eval()
        weights_loaded = True
        logger.info(f"✅ Classifier loaded from {WEIGHTS_PATH} on {device}")
    except Exception as e:
        logger.error(f"❌ Failed to load classifier weights: {e}")
        model = None
        weights_loaded = False
else:
    logger.error(
        f"❌ No trained classifier weights at: {WEIGHTS_PATH}\n"
        "   Run: python training/train_classifier.py --data /path/to/dataset"
    )


# ─────────────────────────────────────────────────────────────────────────────
#  PREDICTION ENDPOINT
# ─────────────────────────────────────────────────────────────────────────────
@router.post("/predict")
async def predict(file: UploadFile = File(...)):
    """
    Classify disease in an apple leaf image using the trained EfficientNet-B0.

    Returns the predicted class (always argmax), confidence, all class
    probabilities, disease info, and a warning if confidence is low.
    """
    # ── Refuse to run without trained weights ────────────────────────────
    if model is None or not weights_loaded:
        raise HTTPException(
            status_code=503,
            detail=(
                "Classification model not available. "
                "Trained weights (efficientnet_apple.pth) are required. "
                "Run: python training/train_classifier.py --data /path/to/dataset"
            ),
        )

    # ── Validate file ────────────────────────────────────────────────────
    if file.content_type not in ["image/jpeg", "image/jpg", "image/png", "image/webp"]:
        raise HTTPException(status_code=400, detail="Invalid image format. Use JPEG, PNG, or WebP.")

    try:
        contents = await file.read()
        image = Image.open(io.BytesIO(contents)).convert("RGB")
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Cannot read image: {e}")

    # ── Model inference — real EfficientNet only ─────────────────────────
    try:
        input_tensor = inference_transform(image).unsqueeze(0).to(device)

        with torch.no_grad():
            logits = model(input_tensor)
            probs = F.softmax(logits, dim=1)

        probs_np = probs.cpu().numpy()[0]
        predicted_idx = int(np.argmax(probs_np))
        confidence = float(probs_np[predicted_idx]) * 100

        probabilities = {
            CLASS_NAMES[i]: round(float(probs_np[i]) * 100, 2)
            for i in range(NUM_CLASSES)
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Inference failed: {e}")

    # ── Always return the highest-probability class ──────────────────────
    predicted_disease = CLASS_NAMES[predicted_idx]

    message = None
    if confidence < LOW_CONFIDENCE_THRESHOLD:
        message = "Low confidence prediction. Please upload a clearer apple leaf image."

    info = DISEASE_INFO.get(predicted_disease, {
        "description": "Apple leaf disease detected.",
        "treatment": "Consult an agricultural expert.",
        "color": "#6b7280",
    })

    response = {
        "success": True,
        "disease": predicted_disease,
        "confidence": round(confidence, 2),
        "probabilities": probabilities,
        "info": info,
        "model_info": {
            "architecture": "EfficientNet-B0",
            "weights_loaded": True,
            "device": str(device),
        },
    }

    if message:
        response["message"] = message

    logger.info(f"🔬 {predicted_disease} | conf={confidence:.1f}%")
    return response