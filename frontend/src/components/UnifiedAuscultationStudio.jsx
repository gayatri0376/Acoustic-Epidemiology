import React, { useState } from 'react';
import { 
  Stethoscope, 
  Mic, 
  UploadCloud, 
  FileAudio, 
  CheckCircle2, 
  AlertCircle, 
  ShieldCheck, 
  Sparkles, 
  FileText, 
  Printer, 
  ChevronRight, 
  RotateCcw,
  Volume2,
  Activity,
  Layers,
  Info
} from 'lucide-react';
import LiveAuscultationRecorder from './LiveAuscultationRecorder';
import AudioPlayer from './AudioPlayer';
import { evaluateAudioSQI } from '../utils/audioQuality';
import { 
  uploadAudioRecording, 
  requestPrediction, 
  requestExplanation, 
  requestDiseasePrediction,
  API_BASE_URL 
} from '../services/api';

const SITES = [
  {
    key: 'POSTERIOR_UPPER_LEFT',
    code: 'P1',
    label: 'Left Posterior Lung',
    sub: 'Upper / Mid Lobe (T3–T4 interspace)',
    view: 'posterior',
    x: 185,
    y: 130,
    hint: 'Place diaphragm midway between spine and left scapula.'
  },
  {
    key: 'LATERAL_LEFT',
    code: 'P2',
    label: 'Left Lateral Chest',
    sub: 'Lingular / Lower Lobe (Mid-axillary 5th space)',
    view: 'lateral',
    x: 215,
    y: 195,
    hint: 'Position in 5th–6th intercostal space along left axillary line.'
  },
  {
    key: 'POSTERIOR_UPPER_RIGHT',
    code: 'P3',
    label: 'Right Posterior Lung',
    sub: 'Upper / Mid Lobe (T3–T4 interspace)',
    view: 'posterior',
    x: 115,
    y: 130,
    hint: 'Place diaphragm at right interscapular region, assessing symmetry.'
  },
  {
    key: 'LATERAL_RIGHT',
    code: 'P4',
    label: 'Right Lateral Chest',
    sub: 'Middle / Lower Lobe (Mid-axillary 4th–5th space)',
    view: 'lateral',
    x: 85,
    y: 195,
    hint: 'Position along right mid-axillary line for right middle lobe.'
  }
];

export default function UnifiedAuscultationStudio({ onExportReport, clinicianName = 'Clinician' }) {
  const [selectedSiteKey, setSelectedSiteKey] = useState('POSTERIOR_UPPER_LEFT');
  const [inputTab, setInputTab] = useState('live'); // 'live' | 'upload'
  const [currentView, setCurrentView] = useState('posterior'); // 'posterior' | 'lateral'
  const [patientId, setPatientId] = useState('PED-2026-08');
  const [ageGroup, setAgeGroup] = useState('TODDLER');
  const [clinicianNotes, setClinicianNotes] = useState('');
  
  // Results per site key: { [key]: { file, recording, sqi, prediction, diseasePrediction, explanation, audioUrl } }
  const [siteResults, setSiteResults] = useState({});
  const [isProcessing, setIsProcessing] = useState(false);
  const [processError, setProcessError] = useState(null);
  const [showGradCam, setShowGradCam] = useState(false);

  const activeSite = SITES.find(s => s.key === selectedSiteKey) || SITES[0];
  const activeResult = siteResults[selectedSiteKey];

  // Process recording/upload for currently active site
  const handleProcessAudio = async (file) => {
    if (!file) return;
    setIsProcessing(true);
    setProcessError(null);
    setShowGradCam(false);

    try {
      // 1. Evaluate Signal Quality Index (SQI)
      const sqi = await evaluateAudioSQI(file);

      // 2. Construct FormData for Django multipart API
      const formData = new FormData();
      formData.append('audio_file', file);
      if (activeSite.key) formData.append('anatomical_location', activeSite.key);
      if (patientId) formData.append('patient_pseudo_id', patientId);
      if (ageGroup) formData.append('patient_age_group', ageGroup);

      const uploadRes = await uploadAudioRecording(formData);

      console.log('[Studio] Upload response:', uploadRes.statusCode, uploadRes.error, uploadRes.rawData);
      if (!uploadRes.success) {
        throw new Error(uploadRes.error || `Upload failed with HTTP ${uploadRes.statusCode || 'unknown'}.`);
      }

      const rec = uploadRes.data;
      if (!rec?.id) {
        throw new Error('Server did not return a valid recording record.');
      }

      // 3. Request AI Predictions in parallel
      const soundPromise = requestPrediction(rec.id);
      const diseasePromise = requestDiseasePrediction(rec.id);
      const [soundRes, diseaseRes] = await Promise.all([soundPromise, diseasePromise]);

      let explRes = null;
      if (soundRes.success && soundRes.data?.id) {
        explRes = await requestExplanation(soundRes.data.id);
      }

      const audioUrl = URL.createObjectURL(file);

      setSiteResults(prev => ({
        ...prev,
        [activeSite.key]: {
          file,
          recording: rec,
          sqi,
          prediction: soundRes.data,
          diseasePrediction: diseaseRes.data,
          explanation: explRes?.data,
          audioUrl,
          timestamp: new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' })
        }
      }));

    } catch (err) {
      console.error('Audio processing error:', err);
      setProcessError(err.message || 'Failed to analyze auscultation audio.');
    } finally {
      setIsProcessing(false);
    }
  };

  // Move to next site
  const handleNextSite = () => {
    const currentIndex = SITES.findIndex(s => s.key === selectedSiteKey);
    const nextSite = SITES[(currentIndex + 1) % SITES.length];
    setSelectedSiteKey(nextSite.key);
    setCurrentView(nextSite.view);
  };

  // Re-record
  const handleClearCurrentSite = () => {
    setSiteResults(prev => {
      const copy = { ...prev };
      delete copy[selectedSiteKey];
      return copy;
    });
  };

  // Multi-Site Pulmonary Synthesis
  const computeSynthesis = () => {
    const count = Object.keys(siteResults).length;
    if (count === 0) {
      return {
        status: 'PENDING',
        headline: 'Auscultation In Progress',
        desc: 'Select a lung point on the chest map and record or upload breath sounds to begin analysis.',
        color: 'var(--text-secondary)'
      };
    }

    const hasWheezeLeft = ['Wheezes', 'Both'].includes(siteResults['POSTERIOR_UPPER_LEFT']?.prediction?.predicted_class) ||
                          ['Wheezes', 'Both'].includes(siteResults['LATERAL_LEFT']?.prediction?.predicted_class);
    const hasWheezeRight = ['Wheezes', 'Both'].includes(siteResults['POSTERIOR_UPPER_RIGHT']?.prediction?.predicted_class) ||
                           ['Wheezes', 'Both'].includes(siteResults['LATERAL_RIGHT']?.prediction?.predicted_class);

    const hasCrackleLeft = ['Crackles', 'Both'].includes(siteResults['POSTERIOR_UPPER_LEFT']?.prediction?.predicted_class) ||
                           ['Crackles', 'Both'].includes(siteResults['LATERAL_LEFT']?.prediction?.predicted_class);
    const hasCrackleRight = ['Crackles', 'Both'].includes(siteResults['POSTERIOR_UPPER_RIGHT']?.prediction?.predicted_class) ||
                            ['Crackles', 'Both'].includes(siteResults['LATERAL_RIGHT']?.prediction?.predicted_class);

    if (hasWheezeLeft && hasWheezeRight) {
      return {
        status: 'BILATERAL_WHEEZE',
        headline: 'Bilateral Diffuse Wheezing',
        desc: 'Continuous musical adventitious sounds across bilateral lung fields. Strong clinical correlation with Asthma or Acute Bronchiolitis.',
        color: '#B06000',
        bg: '#FEF7E0'
      };
    }

    if ((hasCrackleLeft && !hasCrackleRight) || (!hasCrackleLeft && hasCrackleRight)) {
      const side = hasCrackleRight ? 'Right Lung (P3/P4)' : 'Left Lung (P1/P2)';
      return {
        status: 'FOCAL_CRACKLE',
        headline: `Focal Crackles in ${side}`,
        desc: `Discontinuous crackles localized to ${side}. Consistent with unilateral lobar consolidation or focal pneumonia.`,
        color: '#C5221F',
        bg: '#FDF2F0'
      };
    }

    const allNormal = Object.values(siteResults).every(r => r.prediction?.predicted_class === 'Normal');
    if (allNormal && count >= 2) {
      return {
        status: 'CLEAR',
        headline: 'Clear Vesicular Breath Sounds',
        desc: 'Normal physiological respiratory sounds across all examined landmarks with no adventitious wheezes or crackles.',
        color: '#137333',
        bg: '#E6F4EA'
      };
    }

    return {
      status: 'MIXED',
      headline: 'Acoustic Findings Observed',
      desc: 'Adventitious sounds detected. Complete full 4-point exam to refine regional synthesis.',
      color: '#247C78',
      bg: '#E5EFE9'
    };
  };

  const synthesis = computeSynthesis();
  const completedCount = Object.keys(siteResults).length;

  return (
    <div className="unified-studio-container">
      
      {/* 1. TOP STATUS & PATIENT STRIP */}
      <div className="studio-top-bar">
        <div className="studio-patient-badge">
          <Stethoscope size={18} className="text-teal" />
          <div className="patient-meta-text">
            <span className="patient-label">Pediatric Patient:</span>
            <input 
              type="text" 
              value={patientId} 
              onChange={e => setPatientId(e.target.value)} 
              className="patient-inline-input"
              title="Click to change Patient ID"
            />
            <select 
              value={ageGroup} 
              onChange={e => setAgeGroup(e.target.value)}
              className="patient-inline-select"
            >
              <option value="NEONATE">Neonate (0–28d)</option>
              <option value="INFANT">Infant (1–12m)</option>
              <option value="TODDLER">Toddler (1–3y)</option>
              <option value="PRESCHOOL">Preschool (3–5y)</option>
              <option value="SCHOOL_AGE">School-age (6–12y)</option>
              <option value="ADOLESCENT">Adolescent (13–18y)</option>
            </select>
          </div>
        </div>

        {/* Exam Progress Tracker */}
        <div className="studio-exam-tracker">
          <span className="tracker-label">Exam Progress:</span>
          <div className="tracker-pills">
            {SITES.map(s => {
              const res = siteResults[s.key];
              const isSelected = selectedSiteKey === s.key;
              const pred = res?.prediction?.predicted_class;

              return (
                <button
                  key={s.key}
                  type="button"
                  onClick={() => {
                    setSelectedSiteKey(s.key);
                    setCurrentView(s.view);
                  }}
                  className={`tracker-pill ${isSelected ? 'selected' : ''} ${res ? 'completed' : ''} ${pred?.toLowerCase() || ''}`}
                  title={`${s.code} - ${s.label}`}
                >
                  <span className="pill-code">{s.code}</span>
                  {res && <span className="pill-dot" />}
                </button>
              );
            })}
          </div>
          <span className="tracker-count">{completedCount}/4 Completed</span>
        </div>

        {/* Generate PDF Button */}
        <button
          type="button"
          disabled={completedCount === 0}
          onClick={() => {
            if (onExportReport) {
              onExportReport({
                patientId,
                ageGroup,
                clinicianName,
                clinicianNotes,
                siteData: siteResults,
                synthesis,
                examDate: new Date().toLocaleDateString('en-US', {
                  year: 'numeric',
                  month: 'long',
                  day: 'numeric',
                  hour: '2-digit',
                  minute: '2-digit'
                })
              });
            }
          }}
          className="btn btn-primary studio-export-btn"
        >
          <Printer size={16} />
          <span>Export Clinical PDF Report</span>
        </button>
      </div>

      {/* 2. MAIN SPLIT STUDIO: MAP ON LEFT, ACTIVE SPOT ON RIGHT */}
      <div className="studio-main-grid">
        
        {/* LEFT COLUMN: INTERACTIVE CHEST MAP */}
        <div className="studio-map-card">
          <div className="map-card-header">
            <div>
              <h4 className="map-title">Thoracic Auscultation Map</h4>
              <p className="map-sub">Tap any landmark on the chest to auscultate that position.</p>
            </div>

            {/* View Selector */}
            <div className="map-view-toggle">
              <button
                type="button"
                className={`view-btn ${currentView === 'posterior' ? 'active' : ''}`}
                onClick={() => setCurrentView('posterior')}
              >
                Posterior (P1, P3)
              </button>
              <button
                type="button"
                className={`view-btn ${currentView === 'lateral' ? 'active' : ''}`}
                onClick={() => setCurrentView('lateral')}
              >
                Lateral (P2, P4)
              </button>
            </div>
          </div>

          {/* SVG Silhouette with Interactive Hotspots */}
          <div className="map-svg-wrap">
            <svg viewBox="0 0 300 320" className="studio-svg">
              <defs>
                <filter id="studio-glow" x="-20%" y="-20%" width="140%" height="140%">
                  <feGaussianBlur stdDeviation="3" result="blur" />
                  <feComposite in="SourceGraphic" in2="blur" operator="over" />
                </filter>
              </defs>

              {/* Anatomical Torso Silhouette */}
              <path
                d="M 150,15 
                   C 130,15 110,30 85,42
                   C 70,50 48,80 44,115
                   C 40,150 48,220 54,285
                   C 80,295 150,298 150,298
                   C 150,298 220,295 246,285
                   C 252,220 260,150 256,115
                   C 252,80 230,50 215,42
                   C 190,30 170,15 150,15 Z"
                className="studio-silhouette"
              />

              {/* Lungs Contour */}
              <path
                d="M 142,65 C 120,65 92,90 90,140 C 88,190 95,240 136,252 C 142,240 144,180 142,65 Z"
                className="studio-lung-lobar"
              />
              <path
                d="M 158,65 C 180,65 208,90 210,140 C 212,190 205,240 164,252 C 158,240 156,180 158,65 Z"
                className="studio-lung-lobar"
              />

              {/* Spine and Rib Guides */}
              <line x1="150" y1="40" x2="150" y2="280" className="studio-rib-guide" strokeDasharray="3 3" />
              <path d="M 100,105 Q 150,120 200,105" className="studio-rib-guide" />
              <path d="M 94,155 Q 150,175 206,155" className="studio-rib-guide" />
              <path d="M 92,205 Q 150,225 208,205" className="studio-rib-guide" />

              {/* Interactive Hotspots for SITES */}
              {SITES.map(s => {
                const isSelected = selectedSiteKey === s.key;
                const result = siteResults[s.key];
                const pred = result?.prediction?.predicted_class;
                
                // Color mapping
                let fillColor = '#9BAEA6'; // gray unrecorded
                if (pred === 'Normal') fillColor = '#137333'; // green
                else if (pred === 'Wheezes') fillColor = '#B06000'; // orange
                else if (pred === 'Crackles') fillColor = '#C5221F'; // red
                else if (pred === 'Both') fillColor = '#8430CE'; // purple

                return (
                  <g 
                    key={s.key} 
                    className={`studio-hotspot ${isSelected ? 'selected' : ''}`}
                    onClick={() => {
                      setSelectedSiteKey(s.key);
                      setCurrentView(s.view);
                    }}
                  >
                    {/* Pulsing selection halo */}
                    {isSelected && (
                      <circle 
                        cx={s.x} 
                        cy={s.y} 
                        r="22" 
                        className="studio-hotspot-halo" 
                      />
                    )}

                    {/* Main hotspot button circle */}
                    <circle 
                      cx={s.x} 
                      cy={s.y} 
                      r="16" 
                      fill={fillColor}
                      stroke="#FFFFFF"
                      strokeWidth="2.5"
                      className="studio-hotspot-circle"
                      filter={isSelected ? 'url(#studio-glow)' : undefined}
                    />

                    {/* Landmark code text (P1, P2...) */}
                    <text 
                      x={s.x} 
                      y={s.y} 
                      className="studio-hotspot-code"
                    >
                      {s.code}
                    </text>

                    {/* Landmark Subtext */}
                    <text 
                      x={s.x} 
                      y={s.y + 26} 
                      className="studio-hotspot-label"
                    >
                      {pred || s.code}
                    </text>
                  </g>
                );
              })}
            </svg>
          </div>

          {/* Quick Legend Bar */}
          <div className="studio-map-legend">
            <span className="legend-chip"><span className="chip-dot normal" /> Normal</span>
            <span className="legend-chip"><span className="chip-dot wheeze" /> Wheeze</span>
            <span className="legend-chip"><span className="chip-dot crackle" /> Crackle</span>
            <span className="legend-chip"><span className="chip-dot both" /> Both</span>
            <span className="legend-chip"><span className="chip-dot pending" /> Pending</span>
          </div>
        </div>

        {/* RIGHT COLUMN: ACTIVE AUSCULTATION WORKBENCH */}
        <div className="studio-workbench-card">
          
          {/* Active Site Header */}
          <div className="workbench-site-header">
            <div className="site-badge-group">
              <span className="site-code-badge">{activeSite.code}</span>
              <div>
                <h3 className="site-heading">{activeSite.label}</h3>
                <span className="site-subheading">{activeSite.sub}</span>
              </div>
            </div>

            {activeResult && (
              <button
                type="button"
                onClick={handleClearCurrentSite}
                className="btn btn-secondary btn-sm"
                title="Re-record or replace sound for this landmark"
              >
                <RotateCcw size={14} /> Re-record
              </button>
            )}
          </div>

          <div className="site-clinical-hint">
            <Info size={14} className="text-teal" />
            <span>{activeSite.hint}</span>
          </div>

          {processError && (
            <div className="alert alert-error" style={{ margin: '10px 0' }}>
              <AlertCircle size={16} />
              <span>{processError}</span>
            </div>
          )}

          {/* IF NO RESULT YET: SHOW RECORD / UPLOAD CONTROLS */}
          {!activeResult && !isProcessing && (
            <div className="workbench-capture-box">
              
              {/* Dual Tab: Live Microphone vs Upload File */}
              <div className="auscultation-input-mode-tabs">
                <button
                  type="button"
                  className={`mode-tab-btn ${inputTab === 'live' ? 'active' : ''}`}
                  onClick={() => setInputTab('live')}
                >
                  <Mic size={16} />
                  <span>Live Stethoscope / Mic</span>
                  <span className="live-pill">Live</span>
                </button>
                <button
                  type="button"
                  className={`mode-tab-btn ${inputTab === 'upload' ? 'active' : ''}`}
                  onClick={() => setInputTab('upload')}
                >
                  <UploadCloud size={16} />
                  <span>Upload Audio File</span>
                </button>
              </div>

              {/* Live Mode */}
              {inputTab === 'live' && (
                <div className="live-capture-embed">
                  <LiveAuscultationRecorder 
                    onRecordingComplete={handleProcessAudio}
                    disabled={isProcessing}
                  />
                </div>
              )}

              {/* Upload Mode */}
              {inputTab === 'upload' && (
                <div className="upload-capture-embed">
                  <input
                    type="file"
                    id="studio-file-upload"
                    accept=".wav,.flac,.ogg,.mp3"
                    style={{ display: 'none' }}
                    onChange={e => {
                      if (e.target.files?.[0]) handleProcessAudio(e.target.files[0]);
                    }}
                  />
                  <label htmlFor="studio-file-upload" className="studio-dropzone-label">
                    <FileAudio size={44} className="text-teal" />
                    <span className="dropzone-prompt">Click to select audio file for {activeSite.code}</span>
                    <span className="dropzone-support">WAV, FLAC, MP3 (resampled to 8,000 Hz 16-bit PCM)</span>
                  </label>
                </div>
              )}
            </div>
          )}

          {/* PROCESSING STATE */}
          {isProcessing && (
            <div className="workbench-analyzing-card">
              <Activity size={32} className="spin text-teal" />
              <h4>Extracting 128-band Mel-Spectrogram &amp; Deep Features...</h4>
              <p>Filtering Butterworth 50–2,000 Hz, running Model A &amp; Model B inference.</p>
            </div>
          )}

          {/* IF RESULT READY: SHOW INSTANT DIAGNOSIS & EXPLAINABILITY */}
          {activeResult && !isProcessing && (
            <div className="workbench-result-card">
              
              {/* Main Classification Pill */}
              <div className="result-headline-row">
                <div className="result-class-group">
                  <span className="result-eyebrow">Acoustic Sound Classification:</span>
                  <div className="result-badge-row">
                    <span className={`result-pred-badge ${activeResult.prediction?.predicted_class?.toLowerCase()}`}>
                      {activeResult.prediction?.predicted_class}
                    </span>
                    <span className="result-conf-pill">
                      {Math.round((activeResult.prediction?.confidence_score || 0) * 100)}% Confidence
                    </span>
                  </div>
                </div>

                {/* SQI Quality Rating */}
                {activeResult.sqi && (
                  <div className={`result-sqi-badge ${activeResult.sqi.status.toLowerCase()}`}>
                    <ShieldCheck size={15} />
                    <span>SQI {activeResult.sqi.score}/100: {activeResult.sqi.label}</span>
                  </div>
                )}
              </div>

              {/* Pediatric Disease Screening */}
              {activeResult.diseasePrediction && (
                <div className="result-disease-row">
                  <Sparkles size={16} className="text-teal" />
                  <span>Pediatric Disease Model Screening: </span>
                  <strong>{activeResult.diseasePrediction.predicted_disease}</strong>
                  <span className="disease-conf">({Math.round((activeResult.diseasePrediction.confidence_score || 0) * 100)}% confidence)</span>
                </div>
              )}

              {/* Audio Playback Player */}
              {activeResult.audioUrl && (
                <div className="result-player-wrap">
                  <AudioPlayer audioUrl={activeResult.audioUrl} fileName={activeResult.file.name} />
                </div>
              )}

              {/* Grad-CAM Heatmap Toggle */}
              {activeResult.explanation?.gradcam_image_url && (
                <div className="result-gradcam-wrap">
                  <button
                    type="button"
                    className="btn btn-secondary btn-sm"
                    onClick={() => setShowGradCam(!showGradCam)}
                  >
                    <Layers size={14} />
                    <span>{showGradCam ? 'Hide Grad-CAM Heatmap' : 'View Grad-CAM Saliency Heatmap'}</span>
                  </button>

                  {showGradCam && (
                    <div className="gradcam-preview-box">
                      <img 
                        src={`${API_BASE_URL}${activeResult.explanation.gradcam_image_url}`} 
                        alt="Grad-CAM Saliency" 
                        className="gradcam-img"
                      />
                      <span className="gradcam-caption">Red/yellow regions highlight frequencies influencing AI prediction.</span>
                    </div>
                  )}
                </div>
              )}

              {/* Advance to Next Landmark */}
              <div className="result-advance-bar">
                <button
                  type="button"
                  onClick={handleNextSite}
                  className="btn btn-primary btn-large btn-advance"
                >
                  <span>Proceed to Next Auscultation Site</span>
                  <ChevronRight size={18} />
                </button>
              </div>

            </div>
          )}

        </div>

      </div>

      {/* 3. MULTI-SITE REGIONAL PULMONARY SYNTHESIS FOOTER */}
      <div className="studio-synthesis-footer" style={{ backgroundColor: synthesis.bg || '#F8FAF7' }}>
        <div className="synthesis-left">
          <div className="synthesis-pill" style={{ color: synthesis.color, borderColor: synthesis.color }}>
            <Sparkles size={15} />
            <span>{synthesis.headline}</span>
          </div>
          <p className="synthesis-desc">{synthesis.desc}</p>
        </div>

        <div className="synthesis-right">
          <div className="synthesis-notes-inline">
            <input 
              type="text" 
              placeholder="Add quick clinician notes (e.g. respiratory rate, retractions)..."
              value={clinicianNotes}
              onChange={e => setClinicianNotes(e.target.value)}
              className="synthesis-notes-input"
            />
          </div>
        </div>
      </div>

    </div>
  );
}
