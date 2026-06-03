/**
 * Landing Page
 * ==============
 * Homepage with hero section, features overview, and call-to-action.
 * Introduces the Apple Disease Detection System.
 */

import { Link } from 'react-router-dom';
import { motion } from 'framer-motion';
import {
  Microscope, Activity, BarChart3, TrendingUp,
  Upload, ArrowRight, Shield, Zap, Leaf, ChevronRight
} from 'lucide-react';
import './Landing.css';

const features = [
  {
    icon: Microscope,
    title: 'Disease Classification',
    description: 'EfficientNet-powered AI identifies 4 apple leaf diseases: Apple Scab, Black Rot, Cedar Apple Rust, and Healthy.',
    gradient: 'linear-gradient(135deg, #8b5cf6, #7c3aed)',
  },
  {
    icon: Activity,
    title: 'Region Segmentation',
    description: 'U-Net model highlights infected areas on the leaf for precise visual analysis.',
    gradient: 'linear-gradient(135deg, #3b82f6, #2563eb)',
  },
  {
    icon: Shield,
    title: 'Severity Assessment',
    description: 'Calculates exact percentage of infected leaf area from segmentation masks.',
    gradient: 'linear-gradient(135deg, #f97316, #ea580c)',
  },
  {
    icon: TrendingUp,
    title: 'Yield Prediction',
    description: 'Estimates crop yield impact based on disease severity with monthly forecasts.',
    gradient: 'linear-gradient(135deg, #22c55e, #16a34a)',
  },
];

const steps = [
  { number: '01', title: 'Upload', description: 'Take a photo of the apple leaf and upload it' },
  { number: '02', title: 'Analyze', description: 'AI models process and classify the disease' },
  { number: '03', title: 'Results', description: 'Get detailed report with treatment recommendations' },
];

export default function Landing() {
  return (
    <div className="landing-page">
      {/* ── Hero Section ────────────────────────────────────────────────── */}
      <section className="hero" id="hero-section">
        <div className="hero-bg">
          <div className="hero-gradient" />
          <div className="hero-pattern" />
        </div>

        <div className="hero-content container">
          <motion.div
            className="hero-text"
            initial={{ opacity: 0, y: 30 }}
            animate={{ opacity: 1, y: 0 }}
            transition={{ duration: 0.7 }}
          >
            <div className="hero-badge">
              <Zap size={14} />
              <span>AI-Powered Agriculture</span>
            </div>

            <h1 className="hero-title">
              Apple Disease
              <br />
              <span className="gradient-text">Detection System</span>
            </h1>

            <p className="hero-description">
              Upload an apple leaf image and get instant AI-powered disease
              classification, infected region segmentation, severity analysis,
              and yield prediction — all in seconds.
            </p>

            <div className="hero-actions">
              <Link to="/detect" className="btn btn-primary btn-lg" id="get-started-btn">
                <Upload size={18} />
                Start Detection
                <ArrowRight size={18} />
              </Link>
              <a href="#features" className="btn btn-secondary btn-lg" id="learn-more-btn">
                Learn More
              </a>
            </div>

            <div className="hero-stats">
              <div className="hero-stat">
                <span className="stat-num">4</span>
                <span className="stat-desc">Disease Classes</span>
              </div>
              <div className="stat-divider" />
              <div className="hero-stat">
                <span className="stat-num">95%</span>
                <span className="stat-desc">Accuracy</span>
              </div>
              <div className="stat-divider" />
              <div className="hero-stat">
                <span className="stat-num">&lt;5s</span>
                <span className="stat-desc">Analysis Time</span>
              </div>
            </div>
          </motion.div>

          <motion.div
            className="hero-visual"
            initial={{ opacity: 0, scale: 0.9, rotateX: 10 }}
            animate={{ opacity: 1, scale: 1, rotateX: 0 }}
            transition={{ duration: 0.8, delay: 0.2, type: "spring", stiffness: 80 }}
          >
            <div className="visual-card">
              <div className="visual-icon-grid">
                <motion.div className="visual-icon-item" animate={{ y: [0, -8, 0] }} transition={{ duration: 4, repeat: Infinity, ease: "easeInOut" }}>
                  <Microscope size={24} />
                  <span>Classify</span>
                </motion.div>
                <motion.div className="visual-icon-item" animate={{ y: [0, -8, 0] }} transition={{ duration: 4, repeat: Infinity, ease: "easeInOut", delay: 1 }}>
                  <Activity size={24} />
                  <span>Segment</span>
                </motion.div>
                <motion.div className="visual-icon-item" animate={{ y: [0, -8, 0] }} transition={{ duration: 4, repeat: Infinity, ease: "easeInOut", delay: 2 }}>
                  <BarChart3 size={24} />
                  <span>Severity</span>
                </motion.div>
                <motion.div className="visual-icon-item" animate={{ y: [0, -8, 0] }} transition={{ duration: 4, repeat: Infinity, ease: "easeInOut", delay: 3 }}>
                  <TrendingUp size={24} />
                  <span>Predict</span>
                </motion.div>
              </div>
              <motion.div 
                className="visual-leaf-icon"
                animate={{ rotate: [0, 5, -5, 0], scale: [1, 1.05, 1] }}
                transition={{ duration: 6, repeat: Infinity, ease: "linear" }}
              >
                <Leaf size={64} strokeWidth={1} />
              </motion.div>
            </div>
          </motion.div>
        </div>
      </section>

      {/* ── Features Section ────────────────────────────────────────────── */}
      <section className="features-section" id="features">
        <div className="container">
          <motion.div
            className="section-header"
            initial={{ opacity: 0, y: 20 }}
            whileInView={{ opacity: 1, y: 0 }}
            viewport={{ once: true }}
            transition={{ duration: 0.5 }}
          >
            <span className="section-tag">Core Features</span>
            <h2>Comprehensive Leaf Analysis</h2>
            <p>Four powerful AI modules working together to give you complete insights.</p>
          </motion.div>

          <div className="features-grid">
            {features.map((feature, index) => {
              const Icon = feature.icon;
              return (
                <motion.div
                  key={feature.title}
                  className="feature-card card"
                  initial={{ opacity: 0, y: 30, scale: 0.95 }}
                  whileInView={{ opacity: 1, y: 0, scale: 1 }}
                  whileHover={{ y: -8, scale: 1.02 }}
                  viewport={{ once: true }}
                  transition={{ duration: 0.5, delay: index * 0.1, type: "spring", stiffness: 100 }}
                  id={`feature-card-${index}`}
                >
                  <div
                    className="feature-icon"
                    style={{ background: feature.gradient }}
                  >
                    <Icon size={22} />
                  </div>
                  <h3>{feature.title}</h3>
                  <p>{feature.description}</p>
                </motion.div>
              );
            })}
          </div>
        </div>
      </section>

      {/* ── How It Works Section ────────────────────────────────────────── */}
      <section className="how-it-works" id="how-it-works">
        <div className="container">
          <motion.div
            className="section-header"
            initial={{ opacity: 0, y: 20 }}
            whileInView={{ opacity: 1, y: 0 }}
            viewport={{ once: true }}
          >
            <span className="section-tag">How It Works</span>
            <h2>Three Simple Steps</h2>
            <p>Get accurate disease diagnosis in under a minute.</p>
          </motion.div>

          <div className="steps-grid">
            {steps.map((step, index) => (
              <motion.div
                key={step.number}
                className="step-card"
                initial={{ opacity: 0, x: -30 }}
                whileInView={{ opacity: 1, x: 0 }}
                whileHover={{ scale: 1.05 }}
                viewport={{ once: true }}
                transition={{ delay: index * 0.15, type: "spring", stiffness: 120 }}
                id={`step-card-${index}`}
              >
                <span className="step-number">{step.number}</span>
                <h3>{step.title}</h3>
                <p>{step.description}</p>
                {index < steps.length - 1 && (
                  <div className="step-arrow">
                    <ChevronRight size={20} />
                  </div>
                )}
              </motion.div>
            ))}
          </div>

          <motion.div
            className="cta-section"
            initial={{ opacity: 0, y: 20 }}
            whileInView={{ opacity: 1, y: 0 }}
            viewport={{ once: true }}
          >
            <Link to="/detect" className="btn btn-primary btn-lg" id="cta-start-btn">
              <Upload size={18} />
              Try It Now
              <ArrowRight size={18} />
            </Link>
          </motion.div>
        </div>
      </section>

      {/* ── Footer ──────────────────────────────────────────────────────── */}
      <footer className="footer">
        <div className="container">
          <div className="footer-content">
            <div className="footer-logo">
              <Leaf size={18} />
              <span>Apple<strong>Detect</strong></span>
            </div>
            <p>AI-powered apple disease detection for smarter agriculture.</p>
            <p className="footer-copy">© 2026 Apple Disease Detection System. Built for farmers & agronomists.</p>
          </div>
        </div>
      </footer>
    </div>
  );
}
