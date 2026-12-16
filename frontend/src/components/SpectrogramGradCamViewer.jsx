import React, { useEffect, useRef, useState } from 'react';
import { Eye, Sliders, Sparkles, Maximize2 } from 'lucide-react';
import {
  computeAudioSpectrogramData,
  normalizeSoundCode,
  renderGradCamOverlay,
  renderMelSpectrogram,
} from '../utils/acousticEngine';
import { API_BASE_URL } from '../services/api';

/**
 * Interactive Dark-Console Log-Mel Spectrogram & Grad-CAM Saliency Viewer.
 * Renders real server Grad-CAM artifacts when returned, and always renders
 * an interactive client-side STFT Mel-Spectrogram + Grad-CAM blend overlay.
 */
export default function SpectrogramGradCamViewer({
  file = null,
  predictedClass = 'Normal',
  explanation = null,
  compact = false,
}) {
  const baseCanvasRef = useRef(null);
  const overlayCanvasRef = useRef(null);
  const [alpha, setAlpha] = useState(0.55);
  const [spectralData, setSpectralData] = useState(null);
  const [expanded, setExpanded] = useState(false);

  const canonicalClass = normalizeSoundCode(predictedClass);
  const rawPath = explanation?.gradcam_image_url || explanation?.artifact_path || null;
  const serverArtifactUrl = rawPath
    ? rawPath.startsWith('http')
      ? rawPath
      : `${API_BASE_URL.replace(/\/+$/, '')}/${rawPath.replace(/^\/+/, '')}`
    : null;

  useEffect(() => {
    let active = true;
    if (file instanceof Blob || file instanceof File) {
      computeAudioSpectrogramData(file).then((data) => {
        if (active && data) setSpectralData(data);
      });
    } else {
      setSpectralData(null);
    }
    return () => {
      active = false;
    };
  }, [file]);

  useEffect(() => {
    if (baseCanvasRef.current) {
      renderMelSpectrogram(baseCanvasRef.current, canonicalClass, spectralData);
    }
  }, [canonicalClass, spectralData]);

  useEffect(() => {
    if (overlayCanvasRef.current) {
      renderGradCamOverlay(overlayCanvasRef.current, canonicalClass, alpha);
    }
  }, [canonicalClass, alpha]);

  return (
    <div className={`acoustic-console-card ${compact ? 'compact' : ''}`}>
      <div className="acoustic-console-head">
        <div className="console-title-wrap">
          <Sliders size={16} className="console-accent-icon" />
          <div>
            <h4>Log-Mel Spectrogram (50–2,000 Hz) &amp; Grad-CAM XAI</h4>
            <span>
              {spectralData ? 'Live STFT from recording' : '128 Mel-Band Time-Frequency Map'} &bull; Target:{' '}
              <strong>{canonicalClass}</strong>
            </span>
          </div>
        </div>

        <div className="console-head-actions">
          <span className="console-chip">
            <Sparkles size={12} /> Grad-CAM
          </span>
          {!compact && (
            <button
              type="button"
              className="console-expand-btn"
              onClick={() => setExpanded((e) => !e)}
              title="Toggle fullscreen spectrogram"
            >
              <Maximize2 size={14} />
            </button>
          )}
        </div>
      </div>

      {serverArtifactUrl && (
        <div className="console-server-artifact">
          <img src={serverArtifactUrl} alt="Backend Grad-CAM Saliency Map" />
          <span>Backend Conv2D Grad-CAM Output</span>
        </div>
      )}

      <div className="console-canvas-stage">
        <canvas
          ref={baseCanvasRef}
          width={560}
          height={compact ? 190 : 240}
          className="console-base-canvas"
        />
        <canvas
          ref={overlayCanvasRef}
          width={560}
          height={compact ? 190 : 240}
          className="console-overlay-canvas"
        />
      </div>

      <div className="console-controls-bar">
        <div className="console-slider-label">
          <Eye size={14} />
          <span>Grad-CAM Saliency Blend:</span>
          <strong className="font-mono">{Math.round(alpha * 100)}%</strong>
        </div>
        <input
          type="range"
          min={0}
          max={1}
          step={0.05}
          value={alpha}
          onChange={(e) => setAlpha(parseFloat(e.target.value))}
          className="console-alpha-slider"
          aria-label="Grad-CAM saliency opacity"
        />
        <div className="console-band-legend">
          <span className="band-dot band-low" /> <span>0% Spectrogram</span>
          <span className="band-dot band-high" /> <span>100% CNN Focus</span>
        </div>
      </div>

      {expanded && (
        <div className="modal-backdrop" onClick={() => setExpanded(false)}>
          <div className="modal-content acoustic-modal" onClick={(e) => e.stopPropagation()}>
            <div className="modal-header">
              <h4>Expanded Log-Mel Spectrogram &amp; Grad-CAM ({canonicalClass})</h4>
              <button type="button" className="btn btn-ghost" onClick={() => setExpanded(false)}>
                Close
              </button>
            </div>
            <div style={{ padding: '1.25rem' }}>
              <SpectrogramGradCamViewer
                file={file}
                predictedClass={predictedClass}
                explanation={explanation}
                compact={false}
              />
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
