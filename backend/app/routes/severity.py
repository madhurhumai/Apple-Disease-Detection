"""
Severity Route - Disease Severity Calculation
==============================================
Calculates the percentage of infected leaf area from the segmentation mask.
"""

import os
import numpy as np
from PIL import Image
from fastapi import APIRouter, HTTPException, Query
from app.models import calculate_severity

router = APIRouter()

RESULTS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(__file__))), "results")


@router.get("/severity")
async def get_severity(
    image_id: str = Query(..., description="The image ID from the predict endpoint"),
):
    """
    Calculate disease severity based on the segmentation mask.
    
    Formula: severity = (infected_pixels / total_leaf_pixels) × 100
    
    Args:
        image_id: Unique ID of the uploaded image
    
    Returns:
        Severity percentage, level classification, and pixel counts
    """
    # ── Load the mask ───────────────────────────────────────────────────
    mask_path = os.path.join(RESULTS_DIR, f"{image_id}_mask.png")
    
    if not os.path.exists(mask_path):
        raise HTTPException(
            status_code=404,
            detail=f"Segmentation mask not found for image: {image_id}. Run segmentation first.",
        )
    
    try:
        mask = Image.open(mask_path).convert("L")
        mask_array = np.array(mask)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to load mask: {str(e)}")
    
    # ── Calculate severity ──────────────────────────────────────────────
    severity_result = calculate_severity(mask_array)
    
    return {
        "success": True,
        "image_id": image_id,
        **severity_result,
    }
