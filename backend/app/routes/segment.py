"""
Segmentation Route - Real U-Net Inference
===========================================
Uses the trained U-Net model (segmentation_unet.pth) for disease
region segmentation. NO fake/random masks.

Architecture (matches trained checkpoint):
    Encoder:  3→64→128→256→512 (with MaxPool2d)
    Decoder:  768→256, 384→128, 192→64 (bilinear upsample + skip concat)
    Output:   64→1 (sigmoid)
"""

import io
import os
import base64
import logging
import numpy as np
from PIL import Image

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms
from fastapi import APIRouter, UploadFile, File, HTTPException

logger = logging.getLogger(__name__)

router = APIRouter()


# ─────────────────────────────────────────────────────────────────────────────
#  U-Net Architecture (matches trained segmentation_unet.pth exactly)
# ─────────────────────────────────────────────────────────────────────────────
class DoubleConv(nn.Module):
    """Two consecutive Conv2d → ReLU layers."""
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.conv(x)


class UNet(nn.Module):
    """
    U-Net for leaf disease segmentation.

    Architecture matches the checkpoint at Models/segmentation_unet.pth:
    - Encoder: e1(3→64), e2(64→128), e3(128→256), bottleneck(256→512)
    - Decoder: d1(768→256), d2(384→128), d3(192→64) with skip connections
    - Upsampling: bilinear interpolation (NOT ConvTranspose2d)
    - Output: 1-channel sigmoid mask
    """
    def __init__(self):
        super().__init__()
        # Encoder
        self.e1 = DoubleConv(3, 64)
        self.pool1 = nn.MaxPool2d(2)
        self.e2 = DoubleConv(64, 128)
        self.pool2 = nn.MaxPool2d(2)
        self.e3 = DoubleConv(128, 256)
        self.pool3 = nn.MaxPool2d(2)

        # Bottleneck
        self.b = DoubleConv(256, 512)

        # Decoder (input = upsample + skip concatenation)
        self.d1 = DoubleConv(512 + 256, 256)  # 768 input channels
        self.d2 = DoubleConv(256 + 128, 128)  # 384 input channels
        self.d3 = DoubleConv(128 + 64, 64)    # 192 input channels

        # Output
        self.out = nn.Conv2d(64, 1, kernel_size=1)

    def forward(self, x):
        # Encoder path
        e1 = self.e1(x)
        p1 = self.pool1(e1)

        e2 = self.e2(p1)
        p2 = self.pool2(e2)

        e3 = self.e3(p2)
        p3 = self.pool3(e3)

        # Bottleneck
        b = self.b(p3)

        # Decoder with skip connections
        u1 = F.interpolate(b, size=e3.shape[2:], mode="bilinear", align_corners=True)
        u1 = torch.cat([u1, e3], dim=1)   # 512 + 256 = 768
        d1 = self.d1(u1)

        u2 = F.interpolate(d1, size=e2.shape[2:], mode="bilinear", align_corners=True)
        u2 = torch.cat([u2, e2], dim=1)   # 256 + 128 = 384
        d2 = self.d2(u2)

        u3 = F.interpolate(d2, size=e1.shape[2:], mode="bilinear", align_corners=True)
        u3 = torch.cat([u3, e1], dim=1)   # 128 + 64 = 192
        d3 = self.d3(u3)

        return torch.sigmoid(self.out(d3))


# ─────────────────────────────────────────────────────────────────────────────
#  LOAD MODEL
# ─────────────────────────────────────────────────────────────────────────────
device = torch.device("cuda" if torch.cuda.is_available()
                      else "mps" if hasattr(torch.backends, "mps") and torch.backends.mps.is_available()
                      else "cpu")

MODELS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(__file__))), "Models")
UNET_WEIGHTS_PATH = os.path.join(MODELS_DIR, "segmentation_unet.pth")

seg_model = None
seg_weights_loaded = False

try:
    seg_model = UNet()
    if os.path.exists(UNET_WEIGHTS_PATH):
        state_dict = torch.load(UNET_WEIGHTS_PATH, map_location=device, weights_only=True)
        seg_model.load_state_dict(state_dict)
        seg_weights_loaded = True
        logger.info(f"✅ U-Net segmentation model loaded from {UNET_WEIGHTS_PATH}")
    else:
        seg_model = None
        logger.error(f"❌ No segmentation weights found at {UNET_WEIGHTS_PATH}")

    if seg_model is not None:
        seg_model.to(device)
        seg_model.eval()
except Exception as e:
    logger.error(f"❌ Failed to load segmentation model: {e}")
    seg_model = None
    seg_weights_loaded = False


# ─────────────────────────────────────────────────────────────────────────────
#  IMAGE TRANSFORM
# ─────────────────────────────────────────────────────────────────────────────
seg_transform = transforms.Compose([
    transforms.Resize((256, 256)),
    transforms.ToTensor(),
])


# ─────────────────────────────────────────────────────────────────────────────
#  HELPERS
# ─────────────────────────────────────────────────────────────────────────────
def mask_to_base64(mask: np.ndarray) -> str:
    """Convert a numpy mask to base64-encoded PNG."""
    mask_uint8 = (mask * 255).astype(np.uint8)
    img = Image.fromarray(mask_uint8)
    buffer = io.BytesIO()
    img.save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode("utf-8")


def create_overlay(image: Image.Image, mask: np.ndarray, color=(255, 0, 0), alpha=0.4) -> str:
    """Create a colored overlay on the original image where the mask is active."""
    img_resized = image.resize((mask.shape[1], mask.shape[0]))
    overlay = np.array(img_resized, dtype=np.float32)

    infected = mask > 0
    for c, col_val in enumerate(color):
        overlay[infected, c] = overlay[infected, c] * (1 - alpha) + col_val * alpha

    overlay_img = Image.fromarray(overlay.astype(np.uint8))
    buffer = io.BytesIO()
    overlay_img.save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode("utf-8")


# ─────────────────────────────────────────────────────────────────────────────
#  SEGMENTATION ENDPOINT
# ─────────────────────────────────────────────────────────────────────────────
@router.post("/segment")
async def segment(file: UploadFile = File(...)):
    """
    Generate a disease segmentation mask using the trained U-Net model.
    Returns binary mask, overlay image, severity percentage, and risk level.
    """
    # ── Refuse to run without trained weights ────────────────────────────
    if seg_model is None or not seg_weights_loaded:
        raise HTTPException(
            status_code=503,
            detail="Segmentation model not available. Trained U-Net weights (segmentation_unet.pth) are required.",
        )

    if file.content_type not in ["image/jpeg", "image/jpg", "image/png", "image/webp"]:
        raise HTTPException(status_code=400, detail="Invalid image format. Use JPEG, PNG, or WebP.")

    try:
        contents = await file.read()
        image = Image.open(io.BytesIO(contents)).convert("RGB")
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Cannot read image: {e}")

    # ── Run U-Net inference ──────────────────────────────────────────────
    try:
        input_tensor = seg_transform(image).unsqueeze(0).to(device)

        with torch.no_grad():
            output = seg_model(input_tensor)

        # Output shape: [1, 1, 256, 256] → squeeze to [256, 256]
        mask_prob = output.squeeze().cpu().numpy()
        binary_mask = (mask_prob > 0.5).astype(np.uint8)

        # Statistics
        infected_pixels = int(binary_mask.sum())
        total_pixels = binary_mask.shape[0] * binary_mask.shape[1]
        severity = (infected_pixels / total_pixels) * 100 if total_pixels > 0 else 0

        if severity < 5:
            risk = "None"
        elif severity < 10:
            risk = "Low"
        elif severity < 25:
            risk = "Moderate"
        elif severity < 50:
            risk = "High"
        else:
            risk = "Severe"

        # Encode mask and overlay as base64
        encoded_mask = mask_to_base64(binary_mask)
        encoded_overlay = create_overlay(image, binary_mask, color=(255, 50, 50), alpha=0.45)

        return {
            "success": True,
            "severity": round(severity, 2),
            "risk_level": risk,
            "infected_pixels": infected_pixels,
            "total_pixels": total_pixels,
            "mask_base64": encoded_mask,
            "overlay_base64": encoded_overlay,
            "model_info": {
                "architecture": "U-Net",
                "weights_loaded": True,
                "device": str(device),
            },
        }

    except Exception as e:
        logger.error(f"Segmentation inference failed: {e}")
        raise HTTPException(status_code=500, detail=f"Segmentation failed: {e}")