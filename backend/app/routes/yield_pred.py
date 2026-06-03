"""
Yield Route - Yield Prediction Endpoint
========================================
Predicts apple yield based on disease severity levels.
"""

from fastapi import APIRouter, HTTPException, Query
from app.models import predict_yield

router = APIRouter()


@router.get("/yield")
async def get_yield_prediction(
    severity: float = Query(..., ge=0, le=100, description="Disease severity percentage"),
):
    """
    Predict apple yield based on disease severity.
    
    Rules:
        - severity < 10%  → High yield (90-100%)
        - 10-30% severity → Moderate yield (60-89%)
        - severity > 30%  → Low yield (below 60%)
    
    Args:
        severity: Disease severity percentage (0-100)
    
    Returns:
        Yield category, percentage, recommendation, and forecast data
    """
    try:
        yield_result = predict_yield(severity)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Yield prediction failed: {str(e)}")
    
    return {
        "success": True,
        "severity_input": severity,
        **yield_result,
    }
