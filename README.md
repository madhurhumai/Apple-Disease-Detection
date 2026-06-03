# 🍎 Apple Disease Detection System

An AI-powered full-stack web application that helps farmers and agronomists detect apple leaf diseases, segment infected regions, assess severity, and predict yield impact.

## 🚀 Features

- **Disease Classification** — EfficientNet-based model identifies 7 apple leaf diseases
- **Region Segmentation** — U-Net model highlights infected areas on the leaf
- **Severity Assessment** — Calculates exact percentage of infected leaf area
- **Yield Prediction** — Estimates crop yield impact with monthly forecasts
- **Dark Mode** — Toggle between light and dark themes
- **Analysis History** — Browse previous detection results
- **PDF Reports** — Download detailed analysis reports

## 📁 Project Structure

```
apple-disease-detection/
├── frontend/                 # React (Vite) frontend
│   ├── src/
│   │   ├── components/       # Reusable UI components
│   │   │   ├── Navbar.*      # Navigation bar
│   │   │   ├── ImageUploader.*  # Drag & drop upload
│   │   │   ├── ResultDashboard.*  # Analysis results display
│   │   │   └── LoadingOverlay.*   # Processing animation
│   │   ├── pages/            # Route pages
│   │   │   ├── Landing.*     # Homepage
│   │   │   ├── Detect.*      # Detection workflow
│   │   │   └── History.*     # Previous analyses
│   │   ├── context/          # React context providers
│   │   ├── services/         # API service layer
│   │   └── index.css         # Global styles & design tokens
│   └── package.json
├── backend/                  # FastAPI backend
│   ├── app/
│   │   ├── main.py           # FastAPI application entry point
│   │   ├── models.py         # ML models (EfficientNet, U-Net)
│   │   └── routes/           # API endpoints
│   │       ├── predict.py    # /api/predict - Disease classification
│   │       ├── segment.py    # /api/segment - Image segmentation
│   │       ├── severity.py   # /api/severity - Severity calculation
│   │       ├── yield_pred.py # /api/yield - Yield prediction
│   │       └── report.py     # /api/report - PDF report generation
│   └── requirements.txt
├── uploads/                  # Uploaded images (auto-created)
├── results/                  # Segmentation results (auto-created)
└── reports/                  # Generated PDF reports (auto-created)
```

## 🛠️ Tech Stack

| Layer | Technology |
|-------|-----------|
| Frontend | React, Vite, React Router, Chart.js, Framer Motion |
| Backend | Python, FastAPI, Uvicorn |
| ML Models | EfficientNet (classification), U-Net (segmentation) |
| Image Processing | Pillow, NumPy |
| PDF Generation | ReportLab |

## 📦 Installation & Setup

### Prerequisites
- Node.js 18+ and npm
- Python 3.9+

### Backend Setup

```bash
# Navigate to backend directory
cd backend

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Start the API server
uvicorn app.main:app --reload --port 8000
```

### Frontend Setup

```bash
# Navigate to frontend directory
cd frontend

# Install dependencies
npm install

# Start the development server
npm run dev
```

The frontend will run at `http://localhost:5173` and the backend at `http://localhost:8000`.

## 📡 API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| POST | `/api/predict` | Upload image → disease classification |
| GET | `/api/segment?image_id=...&disease=...` | Generate segmentation mask |
| GET | `/api/severity?image_id=...` | Calculate severity percentage |
| GET | `/api/yield?severity=...` | Predict yield based on severity |
| GET | `/api/report?...` | Download PDF report |
| GET | `/api/health` | Health check |

## 🧠 Disease Classes

1. **Healthy** — No disease detected
2. **Apple Scab** — *Venturia inaequalis*
3. **Black Rot** — *Botryosphaeria obtusa*
4. **Cedar Apple Rust** — *Gymnosporangium juniperi-virginianae*
5. **Powdery Mildew** — *Podosphaera leucotricha*
6. **Fire Blight** — *Erwinia amylovora*
7. **Alternaria Leaf Spot** — *Alternaria* species

## 📊 Severity & Yield Logic

```
Severity = (infected_pixels / total_leaf_pixels) × 100

Yield Prediction:
  severity < 10%  → High yield (90-100% of normal)
  10-30% severity → Moderate yield (60-89% of normal)
  severity > 30%  → Low yield (below 60% of normal)
```

## 🚀 Deployment

### Frontend (Vercel)
```bash
cd frontend
npm run build
# Deploy the 'dist' folder to Vercel
```

### Backend (Render)
- Set build command: `pip install -r requirements.txt`
- Set start command: `uvicorn app.main:app --host 0.0.0.0 --port $PORT`

## ⚠️ Note on ML Models

The current implementation uses **simulated model outputs** for demonstration. The architecture is fully ready for real pretrained weights:

1. Place EfficientNet weights in `models/efficientnet_apple.pth`
2. Place U-Net weights in `models/unet_apple.pth`
3. Update `backend/app/models.py` to load real weights

## 📄 License

MIT License — Built for educational and agricultural purposes.
