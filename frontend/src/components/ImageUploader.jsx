/**
 * ImageUploader Component
 * ========================
 * Drag-and-drop image upload area with file selection, preview,
 * and validation. Supports JPEG, PNG, and WebP formats.
 */

import { useCallback, useState } from 'react';
import { useDropzone } from 'react-dropzone';
import { Upload, X, Image as ImageIcon, AlertCircle } from 'lucide-react';
import { motion, AnimatePresence } from 'framer-motion';
import './ImageUploader.css';

export default function ImageUploader({ onImageSelected, isProcessing }) {
  const [preview, setPreview] = useState(null);
  const [fileName, setFileName] = useState('');
  const [error, setError] = useState('');

  const onDrop = useCallback((acceptedFiles, rejectedFiles) => {
    setError('');

    // Handle rejected files
    if (rejectedFiles.length > 0) {
      const rejection = rejectedFiles[0];
      if (rejection.errors[0]?.code === 'file-too-large') {
        setError('File is too large. Maximum size is 10MB.');
      } else if (rejection.errors[0]?.code === 'file-invalid-type') {
        setError('Invalid file type. Please upload a JPEG, PNG, or WebP image.');
      } else {
        setError('Invalid file. Please try again.');
      }
      return;
    }

    if (acceptedFiles.length > 0) {
      const file = acceptedFiles[0];
      setFileName(file.name);

      // Create preview URL
      const reader = new FileReader();
      reader.onload = () => {
        setPreview(reader.result);
      };
      reader.readAsDataURL(file);

      // Pass the file up to the parent component
      onImageSelected(file);
    }
  }, [onImageSelected]);

  const { getRootProps, getInputProps, isDragActive } = useDropzone({
    onDrop,
    accept: {
      'image/jpeg': ['.jpg', '.jpeg'],
      'image/png': ['.png'],
      'image/webp': ['.webp'],
    },
    maxSize: 10 * 1024 * 1024, // 10MB
    multiple: false,
    disabled: isProcessing,
  });

  const clearImage = (e) => {
    e.stopPropagation();
    setPreview(null);
    setFileName('');
    setError('');
    onImageSelected(null);
  };

  return (
    <div className="uploader-container">
      <AnimatePresence mode="wait">
        {!preview ? (
          <motion.div
            key="dropzone"
            initial={{ opacity: 0, scale: 0.98 }}
            animate={{ opacity: 1, scale: 1 }}
            exit={{ opacity: 0, scale: 0.98 }}
            transition={{ duration: 0.2 }}
          >
            <div
              {...getRootProps()}
              className={`dropzone ${isDragActive ? 'drag-active' : ''} ${isProcessing ? 'disabled' : ''}`}
              id="image-dropzone"
            >
              <input {...getInputProps()} id="file-input" />

              <div className="dropzone-content">
                <div className={`upload-icon ${isDragActive ? 'bounce' : ''}`}>
                  <Upload size={32} />
                </div>

                <div className="dropzone-text">
                  <h3>
                    {isDragActive ? 'Drop your image here' : 'Upload Apple Leaf Image'}
                  </h3>
                  <p>
                    Drag & drop an image here, or <span className="browse-link">browse files</span>
                  </p>
                </div>

                <div className="file-info">
                  <span>Supports: JPEG, PNG, WebP</span>
                  <span>•</span>
                  <span>Max size: 10MB</span>
                </div>
              </div>
            </div>
          </motion.div>
        ) : (
          <motion.div
            key="preview"
            initial={{ opacity: 0, scale: 0.98 }}
            animate={{ opacity: 1, scale: 1 }}
            exit={{ opacity: 0, scale: 0.98 }}
            transition={{ duration: 0.2 }}
            className="preview-container"
          >
            <div className="preview-card" id="image-preview">
              <div className="preview-image-wrapper">
                <img src={preview} alt="Leaf preview" className="preview-image" />
                {!isProcessing && (
                  <button
                    className="clear-btn"
                    onClick={clearImage}
                    aria-label="Remove image"
                    id="clear-image-btn"
                  >
                    <X size={16} />
                  </button>
                )}
              </div>

              <div className="preview-info">
                <ImageIcon size={16} />
                <span className="preview-filename">{fileName}</span>
              </div>
            </div>
          </motion.div>
        )}
      </AnimatePresence>

      {/* Error message */}
      <AnimatePresence>
        {error && (
          <motion.div
            initial={{ opacity: 0, y: -10 }}
            animate={{ opacity: 1, y: 0 }}
            exit={{ opacity: 0, y: -10 }}
            className="upload-error"
            id="upload-error"
          >
            <AlertCircle size={16} />
            <span>{error}</span>
          </motion.div>
        )}
      </AnimatePresence>
    </div>
  );
}
