/**
 * LoadingOverlay Component
 * =========================
 * Animated loading indicator shown during AI analysis processing.
 * Displays step-by-step progress with visual feedback.
 */

import { motion } from 'framer-motion';
import { Loader2, ScanLine, Brain, BarChart3, TrendingUp } from 'lucide-react';
import { useState, useEffect } from 'react';
import './LoadingOverlay.css';

const STEPS = [
  { icon: ScanLine, label: 'Preprocessing image...', delay: 0 },
  { icon: Brain, label: 'Classifying disease...', delay: 1500 },
];

export default function LoadingOverlay() {
  const [activeStep, setActiveStep] = useState(0);

  useEffect(() => {
    const timers = STEPS.map((step, index) =>
      setTimeout(() => setActiveStep(index), step.delay)
    );
    return () => timers.forEach(clearTimeout);
  }, []);

  return (
    <motion.div
      className="loading-overlay"
      initial={{ opacity: 0, backdropFilter: "blur(0px)" }}
      animate={{ opacity: 1, backdropFilter: "blur(12px)" }}
      exit={{ opacity: 0, backdropFilter: "blur(0px)" }}
      transition={{ duration: 0.5 }}
      id="loading-overlay"
    >
      <div className="loading-card">
        {/* Animated Apple Icon */}
        <div className="loading-visual">
          <div className="pulse-ring" />
          <div className="pulse-ring delay-1" />
          <div className="pulse-ring delay-2" />
          <div className="loading-center-icon">
            <Loader2 size={28} className="spin-icon" />
          </div>
        </div>

        <h3 className="loading-title">Analyzing Your Image</h3>
        <p className="loading-subtitle">Our AI models are processing the leaf image</p>

        {/* Step Progress */}
        <div className="loading-steps">
          {STEPS.map((step, index) => {
            const Icon = step.icon;
            const isActive = index === activeStep;
            const isCompleted = index < activeStep;

            return (
              <motion.div
                key={index}
                className={`loading-step ${isActive ? 'active' : ''} ${isCompleted ? 'completed' : ''}`}
                initial={{ opacity: 0, x: -20 }}
                animate={{
                  opacity: isActive ? 1 : isCompleted ? 0.6 : 0.2,
                  x: isActive ? 10 : 0,
                  scale: isActive ? 1.05 : 1,
                }}
                transition={{ duration: 0.4, type: "spring", stiffness: 200, damping: 20 }}
              >
                <motion.div 
                  className="step-icon-wrapper"
                  animate={{ 
                    rotate: isActive ? [0, 15, -15, 0] : 0,
                    scale: isActive ? [1, 1.2, 1] : 1
                  }}
                  transition={{ duration: 1.5, repeat: isActive ? Infinity : 0 }}
                >
                  <Icon size={18} />
                </motion.div>
                <span>{step.label}</span>
                {isActive && (
                  <motion.div
                    className="step-dot"
                    initial={{ scale: 0, opacity: 0 }}
                    animate={{ scale: [1, 2.5, 1], opacity: [1, 0, 1] }}
                    transition={{ duration: 1.5, repeat: Infinity, ease: "easeInOut" }}
                  />
                )}
              </motion.div>
            );
          })}
        </div>
      </div>
    </motion.div>
  );
}
