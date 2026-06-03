/**
 * API Service — Apple Disease Detection
 * ========================================
 * All API calls to the FastAPI backend.
 * Only real trained model inference — no fallbacks.
 *
 * Classes: Apple Scab, Black Rot, Cedar Apple Rust, Healthy
 */

const API_BASE = 'http://localhost:8000/api';

/**
 * POST /api/predict — Disease classification
 * Returns: { success, disease, confidence, probabilities, info, model_info }
 * Returns HTTP 503 if trained weights are missing.
 */
export async function predictDisease(imageFile) {
  const formData = new FormData();
  formData.append('file', imageFile);

  const response = await fetch(`${API_BASE}/predict`, {
    method: 'POST',
    body: formData,
  });

  if (!response.ok) {
    const error = await response.json().catch(() => ({ detail: 'Classification failed' }));
    throw new Error(error.detail || 'Classification failed');
  }

  return response.json();
}

/**
 * POST /api/segment — U-Net segmentation
 * Returns: { success, severity, risk_level, mask_base64, overlay_base64, ... }
 * Returns HTTP 503 if U-Net weights are missing.
 */
export async function segmentImage(imageFile) {
  const formData = new FormData();
  formData.append('file', imageFile);

  const response = await fetch(`${API_BASE}/segment`, {
    method: 'POST',
    body: formData,
  });

  if (!response.ok) {
    const error = await response.json().catch(() => ({ detail: 'Segmentation failed' }));
    throw new Error(error.detail || 'Segmentation failed');
  }

  return response.json();
}

/**
 * GET /api/yield?severity=... — Yield prediction
 */
export async function getYieldPrediction(severity) {
  const params = new URLSearchParams({ severity: severity.toString() });
  const response = await fetch(`${API_BASE}/yield?${params}`);

  if (!response.ok) {
    const error = await response.json().catch(() => ({ detail: 'Yield prediction failed' }));
    throw new Error(error.detail || 'Yield prediction failed');
  }

  return response.json();
}

/**
 * Report URL builder
 */
export function getReportUrl(params) {
  const queryParams = new URLSearchParams(params);
  return `${API_BASE}/report?${queryParams}`;
}

/**
 * Full analysis pipeline: predict → segment → yield
 * Each step is independent — failures are caught per-step.
 */
export async function runFullAnalysis(imageFile) {
  // Step 1: Disease classification (required)
  const prediction = await predictDisease(imageFile);

  // Step 2: Segmentation (optional — may fail if U-Net not loaded)
  let segmentation = null;
  try {
    segmentation = await segmentImage(imageFile);
  } catch (e) {
    console.warn('Segmentation step failed:', e.message);
  }

  // Step 3: Yield prediction based on severity
  let yieldPrediction = null;
  try {
    const severityValue = segmentation?.severity ?? 0;
    yieldPrediction = await getYieldPrediction(severityValue);
  } catch (e) {
    console.warn('Yield prediction failed:', e.message);
  }

  return {
    prediction,
    segmentation,
    severity: segmentation ? {
      success: true,
      severity_percentage: segmentation.severity,
      severity_level: segmentation.risk_level,
      infected_pixels: segmentation.infected_pixels,
      total_pixels: segmentation.total_pixels,
    } : null,
    yieldPrediction,
  };
}
