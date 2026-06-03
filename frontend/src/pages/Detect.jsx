/**
 * Detect Page
 * =============
 * Main detection workflow page with image upload and results display.
 * Orchestrates the full analysis pipeline:
 *   Upload → Classify → Segment → Severity → Yield
 */

import { useState } from 'react';
import { AnimatePresence, motion } from 'framer-motion';
import { AlertCircle, RotateCcw, Leaf } from 'lucide-react';
import ImageUploader from '../components/ImageUploader';
import LoadingOverlay from '../components/LoadingOverlay';
import ResultDashboard from '../components/ResultDashboard';
import { runFullAnalysis } from '../services/api';
import './Detect.css';

export default function Detect() {
  const [selectedFile, setSelectedFile] = useState(null);
  const [isProcessing, setIsProcessing] = useState(false);
  const [results, setResults] = useState(null);
  const [error, setError] = useState('');

  /**
   * Handle image selection from the uploader
   */
  const handleImageSelected = (file) => {
    setSelectedFile(file);
    setResults(null);
    setError('');
  };

  /**
   * Run the full analysis pipeline
   */
  const handleAnalyze = async () => {
    if (!selectedFile) return;

    setIsProcessing(true);
    setError('');
    setResults(null);

    try {
      const analysisResults = await runFullAnalysis(selectedFile);
      setResults(analysisResults);

      // Save to history in localStorage
      saveToHistory(analysisResults);
    } catch (err) {
      console.error('Analysis failed:', err);
      setError(err.message || 'Analysis failed. Please try again.');
    } finally {
      setIsProcessing(false);
    }
  };

  /**
   * Save analysis result to localStorage for history page
   */
  const saveToHistory = (analysisResults) => {
    try {
      const history = JSON.parse(localStorage.getItem('apple-detect-history') || '[]');
      const entry = {
        id: Date.now(),
        timestamp: new Date().toISOString(),
        filename: selectedFile.name,
        disease: analysisResults.prediction?.disease ?? 'Unknown',
        confidence: analysisResults.prediction?.confidence ?? 0,
        severity: analysisResults.severity?.severity_percentage ?? 0,
        yieldCategory: analysisResults.yieldPrediction?.category ?? 'Unknown',
        imageUrl: analysisResults.prediction?.image_url ?? null,
      };
      history.unshift(entry);
      // Keep only last 20 entries
      localStorage.setItem('apple-detect-history', JSON.stringify(history.slice(0, 20)));
    } catch (e) {
      console.warn('Failed to save history:', e);
    }
  };

  /**
   * Reset the detection workflow
   */
  const handleReset = () => {
    setSelectedFile(null);
    setResults(null);
    setError('');
    setIsProcessing(false);
  };

  return (
    <div className="detect-page">
      <div className="container">
        {/* Page Header */}
        <motion.div
          className="detect-header"
          initial={{ opacity: 0, y: 20 }}
          animate={{ opacity: 1, y: 0 }}
          transition={{ duration: 0.5 }}
        >
          <div className="detect-header-icon">
            <Leaf size={24} />
          </div>
          <h1>Disease Detection</h1>
          <p>Upload a photo of an apple leaf to analyze for diseases</p>
        </motion.div>

        {/* Upload Section */}
        {!results && !isProcessing && (
          <motion.div
            className="upload-section"
            initial={{ opacity: 0, y: 20 }}
            animate={{ opacity: 1, y: 0 }}
            transition={{ duration: 0.5, delay: 0.1 }}
          >
            <ImageUploader
              onImageSelected={handleImageSelected}
              isProcessing={isProcessing}
            />

            {/* Analyze Button */}
            {selectedFile && (
              <motion.div
                className="analyze-action"
                initial={{ opacity: 0, y: 10 }}
                animate={{ opacity: 1, y: 0 }}
                transition={{ duration: 0.3 }}
              >
                <button
                  className="btn btn-primary btn-lg analyze-btn"
                  onClick={handleAnalyze}
                  disabled={isProcessing}
                  id="analyze-btn"
                >
                  <Leaf size={18} />
                  Analyze Leaf
                </button>
              </motion.div>
            )}
          </motion.div>
        )}

        {/* Loading State */}
        <AnimatePresence>
          {isProcessing && <LoadingOverlay />}
        </AnimatePresence>

        {/* Error State */}
        <AnimatePresence>
          {error && (
            <motion.div
              className="error-container"
              initial={{ opacity: 0, y: 10 }}
              animate={{ opacity: 1, y: 0 }}
              exit={{ opacity: 0, y: -10 }}
              id="error-container"
            >
              <div className="error-card">
                <AlertCircle size={24} />
                <div>
                  <h3>Analysis Failed</h3>
                  <p>{error}</p>
                </div>
                <button
                  className="btn btn-secondary"
                  onClick={handleReset}
                  id="retry-btn"
                >
                  <RotateCcw size={16} />
                  Try Again
                </button>
              </div>
            </motion.div>
          )}
        </AnimatePresence>

        {/* Results */}
        {results && (
          <div className="results-section">
            <div className="results-header">
              <h2>Analysis Results</h2>
              <button
                className="btn btn-secondary"
                onClick={handleReset}
                id="new-analysis-btn"
              >
                <RotateCcw size={16} />
                New Analysis
              </button>
            </div>
            <ResultDashboard results={results} />
          </div>
        )}
      </div>
    </div>
  );
}
