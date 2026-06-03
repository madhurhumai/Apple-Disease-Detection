/**
 * ResultDashboard Component
 * ==========================
 * Full analysis results:
 * - Disease classification with confidence
 * - Probability bars for all 4 classes
 * - U-Net segmentation overlay image
 * - Severity percentage & risk level
 * - Yield prediction
 * - Model info
 */

import { motion } from 'framer-motion';
import {
  AlertTriangle, Microscope, Leaf, Activity, TrendingUp, BarChart3
} from 'lucide-react';
import { useTheme } from '../context/ThemeContext';
import './ResultDashboard.css';

// The 4 valid disease classes
const VALID_CLASSES = ['Apple Scab', 'Black Rot', 'Cedar Apple Rust', 'Healthy'];

const containerVariants = {
  hidden: { opacity: 0 },
  visible: {
    opacity: 1,
    transition: { staggerChildren: 0.12, delayChildren: 0.1 },
  },
};

const cardVariants = {
  hidden: { opacity: 0, y: 40, scale: 0.95 },
  visible: {
    opacity: 1,
    y: 0,
    scale: 1,
    transition: { type: 'spring', stiffness: 100, damping: 15 },
  },
};

export default function ResultDashboard({ results }) {
  const { theme } = useTheme();
  const { prediction, segmentation, severity, yieldPrediction } = results;

  const isLowConfidence = prediction.confidence < 70;
  const hasWarning = prediction.message;

  const getConfidenceBadge = (confidence) => {
    if (confidence >= 80) return 'badge-success';
    if (confidence >= 50) return 'badge-warning';
    return 'badge-danger';
  };

  const getSeverityColor = (pct) => {
    if (pct < 5) return '#22c55e';
    if (pct < 10) return '#84cc16';
    if (pct < 20) return '#eab308';
    if (pct < 30) return '#f97316';
    return '#ef4444';
  };

  return (
    <motion.div
      className="result-dashboard"
      variants={containerVariants}
      initial="hidden"
      animate="visible"
      id="result-dashboard"
    >
      {/* ── Warning Banner (low confidence) ───────────────────────────── */}
      {hasWarning && (
        <motion.div className="result-card warning-card" variants={cardVariants} id="warning-card">
          <div className="warning-banner">
            <AlertTriangle size={24} className="warning-icon" />
            <div>
              <h3>Low Confidence</h3>
              <p>{prediction.message}</p>
            </div>
          </div>
        </motion.div>
      )}

      {/* ── Disease Classification Card ────────────────────────────────── */}
      <motion.div
        className="result-card classification-card"
        variants={cardVariants}
        id="classification-card"
        whileHover={{ y: -5, transition: { duration: 0.2 } }}
      >
        <div className="card-header">
          <div className="card-icon classification-icon"><Microscope size={20} /></div>
          <h3>Disease Classification</h3>
        </div>

        <div className="classification-result">
          <div className="disease-name-row">
            <div className="disease-indicator" style={{ backgroundColor: prediction.info?.color || '#22c55e' }} />
            <h2 className="disease-name">{prediction.disease}</h2>
          </div>

          <div className="confidence-row">
            <span className="confidence-label">Confidence</span>
            <span className={`badge ${getConfidenceBadge(prediction.confidence)}`}>
              {prediction.confidence}%
            </span>
          </div>

          {prediction.info?.description && (
            <p className="disease-description">{prediction.info.description}</p>
          )}

          {prediction.info?.treatment && (
            <div className="treatment-box">
              <Leaf size={16} />
              <div>
                <strong>Recommended Treatment</strong>
                <p>{prediction.info.treatment}</p>
              </div>
            </div>
          )}
        </div>

        {/* Probability bars */}
        {prediction.probabilities && (
          <div className="probability-bars">
            <h4>Class Probabilities</h4>
            {Object.entries(prediction.probabilities)
              .sort(([, a], [, b]) => b - a)
              .map(([disease, prob]) => (
                <div key={disease} className="prob-row">
                  <span className="prob-label">{disease}</span>
                  <div className="prob-bar-track">
                    <motion.div
                      className="prob-bar-fill"
                      initial={{ width: 0 }}
                      animate={{ width: `${prob}%` }}
                      transition={{ duration: 1, delay: 0.3, ease: 'easeOut' }}
                      style={{
                        background: disease === prediction.disease
                          ? 'linear-gradient(90deg, var(--color-primary-500), var(--color-primary-600))'
                          : 'var(--color-neutral-300)',
                      }}
                    />
                  </div>
                  <span className="prob-value">{prob}%</span>
                </div>
              ))}
          </div>
        )}
      </motion.div>

      {/* ── Segmentation Card (U-Net overlay) ──────────────────────────── */}
      {segmentation && segmentation.success && (
        <motion.div
          className="result-card segmentation-card"
          variants={cardVariants}
          id="segmentation-card"
          whileHover={{ y: -5, transition: { duration: 0.2 } }}
        >
          <div className="card-header">
            <div className="card-icon segmentation-icon"><Activity size={20} /></div>
            <h3>Disease Segmentation (U-Net)</h3>
          </div>

          <div className="segmentation-images">
            {segmentation.overlay_base64 && (
              <div className="seg-image-panel">
                <span className="panel-label">Infected Area Overlay</span>
                <div className="comparison-image-wrapper">
                  <img
                    src={`data:image/png;base64,${segmentation.overlay_base64}`}
                    alt="Disease overlay"
                    className="comparison-image"
                  />
                </div>
              </div>
            )}
            {segmentation.mask_base64 && (
              <div className="seg-image-panel">
                <span className="panel-label">Segmentation Mask</span>
                <div className="comparison-image-wrapper">
                  <img
                    src={`data:image/png;base64,${segmentation.mask_base64}`}
                    alt="Segmentation mask"
                    className="comparison-image"
                  />
                </div>
              </div>
            )}
          </div>
        </motion.div>
      )}

      {/* ── Severity Card ──────────────────────────────────────────────── */}
      {severity && severity.success && (
        <motion.div
          className="result-card severity-card-item"
          variants={cardVariants}
          id="severity-card"
          whileHover={{ y: -5, transition: { duration: 0.2 } }}
        >
          <div className="card-header">
            <div className="card-icon severity-icon"><BarChart3 size={20} /></div>
            <h3>Disease Severity</h3>
          </div>

          <div className="severity-content">
            <div className="severity-gauge">
              <div className="severity-number" style={{ color: getSeverityColor(severity.severity_percentage) }}>
                {severity.severity_percentage}%
              </div>
              <div className="severity-bar-container">
                <div className="prob-bar-track" style={{ height: '10px' }}>
                  <motion.div
                    className="prob-bar-fill"
                    initial={{ width: 0 }}
                    animate={{ width: `${Math.min(severity.severity_percentage, 100)}%` }}
                    transition={{ duration: 1.5, ease: 'easeOut' }}
                    style={{ background: getSeverityColor(severity.severity_percentage), height: '100%' }}
                  />
                </div>
                <div className="severity-scale">
                  <span>None</span><span>Low</span><span>Moderate</span><span>High</span><span>Severe</span>
                </div>
              </div>
            </div>

            <div className="severity-stats">
              <div className="stat-item">
                <span className="stat-label">Risk Level</span>
                <span className="stat-value">{severity.severity_level}</span>
              </div>
              <div className="stat-item">
                <span className="stat-label">Infected Pixels</span>
                <span className="stat-value">{severity.infected_pixels?.toLocaleString()}</span>
              </div>
            </div>
          </div>
        </motion.div>
      )}

      {/* ── Yield Prediction Card ──────────────────────────────────────── */}
      {yieldPrediction && yieldPrediction.success && (
        <motion.div
          className="result-card yield-card-item"
          variants={cardVariants}
          id="yield-card"
          whileHover={{ y: -5, transition: { duration: 0.2 } }}
        >
          <div className="card-header">
            <div className="card-icon yield-icon"><TrendingUp size={20} /></div>
            <h3>Yield Prediction</h3>
          </div>

          <div className="yield-content">
            <div className="yield-summary">
              <div className="yield-category-display">
                <span className="yield-emoji">{yieldPrediction.icon || '📊'}</span>
                <div>
                  <div className="yield-cat-label">Expected Yield</div>
                  <div className="yield-cat-value" style={{ color: yieldPrediction.color }}>
                    {yieldPrediction.category} ({yieldPrediction.yield_percentage}%)
                  </div>
                </div>
              </div>

              {yieldPrediction.recommendation && (
                <div className="yield-recommendation">
                  <Leaf size={16} />
                  <p>{yieldPrediction.recommendation}</p>
                </div>
              )}
            </div>
          </div>
        </motion.div>
      )}

      {/* ── Model Info Footer ─────────────────────────────────────────── */}
      {prediction.model_info && (
        <motion.div className="result-card model-info-card" variants={cardVariants} id="model-info-card">
          <div className="model-info-row">
            <span className="model-info-label">Classifier</span>
            <span className="model-info-value trained">
              ✅ {prediction.model_info.architecture} (Trained)
            </span>
          </div>
          {segmentation?.model_info && (
            <div className="model-info-row">
              <span className="model-info-label">Segmentation</span>
              <span className="model-info-value trained">
                ✅ {segmentation.model_info.architecture} (Trained)
              </span>
            </div>
          )}
          <div className="model-info-row">
            <span className="model-info-label">Device</span>
            <span className="model-info-value">{prediction.model_info.device}</span>
          </div>
          <div className="model-info-row">
            <span className="model-info-label">Classes</span>
            <span className="model-info-value">{VALID_CLASSES.join(', ')}</span>
          </div>
        </motion.div>
      )}
    </motion.div>
  );
}
