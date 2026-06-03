"""
Apple Disease Detection System - Main FastAPI Application
=========================================================
This is the entry point for the backend API server.
It sets up CORS, mounts static files, and includes all route modules.
"""

import os
import uuid
from datetime import datetime
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse

# Import our route modules
from app.routes import predict, segment, severity, yield_pred, report

# ── Create the FastAPI application ──────────────────────────────────────────
app = FastAPI(
    title="Apple Disease Detection System",
    description="AI-powered apple leaf disease detection, segmentation, and yield prediction",
    version="1.0.0",
)

# ── CORS Configuration ─────────────────────────────────────────────────────
# Allow the React frontend (running on port 5173) to communicate with this API
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://localhost:5174", "http://localhost:3000", "*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Create necessary directories ───────────────────────────────────────────
UPLOAD_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "uploads")
RESULTS_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "results")
REPORTS_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "reports")

for directory in [UPLOAD_DIR, RESULTS_DIR, REPORTS_DIR]:
    os.makedirs(directory, exist_ok=True)

# ── Mount static file directories ──────────────────────────────────────────
app.mount("/uploads", StaticFiles(directory=UPLOAD_DIR), name="uploads")
app.mount("/results", StaticFiles(directory=RESULTS_DIR), name="results")
app.mount("/reports", StaticFiles(directory=REPORTS_DIR), name="reports")

# ── Include API routes ─────────────────────────────────────────────────────
app.include_router(predict.router, prefix="/api", tags=["Prediction"])
app.include_router(segment.router, prefix="/api", tags=["Segmentation"])
app.include_router(severity.router, prefix="/api", tags=["Severity"])
app.include_router(yield_pred.router, prefix="/api", tags=["Yield"])
app.include_router(report.router, prefix="/api", tags=["Report"])


@app.get("/")
async def root():
    """Health check endpoint"""
    return {
        "status": "healthy",
        "service": "Apple Disease Detection System",
        "version": "1.0.0",
        "timestamp": datetime.now().isoformat(),
    }


@app.get("/api/health")
async def health_check():
    """Detailed health check"""
    return {
        "status": "healthy",
        "models_loaded": True,
        "upload_dir": os.path.exists(UPLOAD_DIR),
        "timestamp": datetime.now().isoformat(),
    }
