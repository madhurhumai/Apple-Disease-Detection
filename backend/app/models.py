"""
ML Models - Shared model utilities
=====================================
Provides disease info, severity calculation, and yield prediction
for the Apple Disease Detection System (4 classes only).
"""

import random
import numpy as np

# ── Apple Disease Classes (4 only) ──────────────────────────────────────────
DISEASE_CLASSES = [
    "Apple Scab",
    "Black Rot",
    "Cedar Apple Rust",
    "Healthy",
]

# Disease descriptions (only the 4 target classes + Unknown)
DISEASE_INFO = {
    "Healthy": {
        "description": "The leaf appears healthy with no visible signs of disease.",
        "treatment": "No treatment needed. Continue regular maintenance.",
        "color": "#22c55e",
    },
    "Apple Scab": {
        "description": "Fungal disease caused by Venturia inaequalis. Dark, olive-green to brown lesions on leaves.",
        "treatment": "Apply fungicides containing captan or myclobutanil. Remove fallen leaves to reduce inoculum.",
        "color": "#854d0e",
    },
    "Black Rot": {
        "description": "Caused by Botryosphaeria obtusa. Brown lesions with concentric rings on leaves.",
        "treatment": "Prune dead wood, apply fungicide during growing season. Remove mummified fruits.",
        "color": "#1c1917",
    },
    "Cedar Apple Rust": {
        "description": "Caused by Gymnosporangium juniperi-virginianae. Yellow-orange spots on upper leaf surface.",
        "treatment": "Apply fungicide in spring. Remove nearby cedar/juniper trees if possible.",
        "color": "#ea580c",
    },
}


def calculate_severity(mask_array: np.ndarray) -> dict:
    """
    Calculate disease severity from segmentation mask.
    Formula: severity = (infected_pixels / total_leaf_pixels) × 100
    """
    total_pixels = mask_array.size
    infected_pixels = np.count_nonzero(mask_array)

    severity_pct = (infected_pixels / total_pixels) * 100 if total_pixels > 0 else 0
    severity_pct = round(severity_pct, 2)

    if severity_pct < 5:
        level, color = "None", "#22c55e"
    elif severity_pct < 10:
        level, color = "Low", "#84cc16"
    elif severity_pct < 20:
        level, color = "Moderate", "#eab308"
    elif severity_pct < 30:
        level, color = "High", "#f97316"
    else:
        level, color = "Severe", "#ef4444"

    return {
        "severity_percentage": severity_pct,
        "level": level,
        "color": color,
        "infected_pixels": int(infected_pixels),
        "total_pixels": int(total_pixels),
    }


def predict_yield(severity_pct: float) -> dict:
    """
    Predict apple yield based on disease severity.

    Rules:
        severity < 10%  → High yield (90-100%)
        10-30%          → Moderate yield (60-89%)
        > 30%           → Low yield (below 60%)
    """
    if severity_pct < 10:
        yield_category = "High"
        yield_pct = round(random.uniform(90, 100), 1)
        recommendation = "Minimal disease impact expected. Maintain current management practices."
        color, icon = "#22c55e", "📈"
    elif severity_pct < 30:
        yield_category = "Moderate"
        yield_pct = round(random.uniform(60, 89), 1)
        recommendation = "Moderate yield reduction expected. Apply recommended treatments promptly."
        color, icon = "#eab308", "📊"
    else:
        yield_category = "Low"
        yield_pct = round(random.uniform(20, 59), 1)
        recommendation = "Significant yield loss expected. Immediate intervention required."
        color, icon = "#ef4444", "📉"

    months = ["Jan", "Feb", "Mar", "Apr", "May", "Jun",
              "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    normal_yield = [0, 0, 5, 15, 30, 50, 70, 90, 95, 100, 60, 20]
    predicted_yield_data = [round(val * (yield_pct / 100), 1) for val in normal_yield]

    return {
        "category": yield_category,
        "yield_percentage": yield_pct,
        "recommendation": recommendation,
        "color": color,
        "icon": icon,
        "monthly_forecast": {
            "months": months,
            "normal": normal_yield,
            "predicted": predicted_yield_data,
        },
    }
