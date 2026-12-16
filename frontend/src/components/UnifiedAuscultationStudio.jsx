import React, { useState } from 'react';
import {
  Stethoscope,
  Mic,
  UploadCloud,
  FileAudio,
  AlertCircle,
  ShieldCheck,
  Sparkles,
  Printer,
  ChevronRight,
  RotateCcw,
  Activity,
  Info,
  Volume2,
  GitCompare,
} from 'lucide-react';
import LiveAuscultationRecorder from './LiveAuscultationRecorder';
import AudioPlayer from './AudioPlayer';
import SpectrogramGradCamViewer from './SpectrogramGradCamViewer';
import ClinicianAssessmentPanel from './ClinicianAssessmentPanel';
import { evaluateAudioSQI } from '../utils/audioQuality';
import { createSampleAudioFile, normalizeSoundCode } from '../utils/acousticEngine';
import { CLINICAL_PRESETS } from '../services/demoData';
import {
  uploadAudioRecording,
  requestPrediction,
  requestExplanation,
  requestDiseasePrediction,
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
    hint: 'Place diaphragm midway between spine and left scapula.',
  },
  {
    key: 'LATERAL_LEFT',
    code: 'P2',
    label: 'Left Lateral Chest',
    sub: 'Lingular / Lower Lobe (Mid-axillary 5th space)',
    view: 'lateral',
    x: 215,
    y: 195,
    hint: 'Position in 5th–6th intercostal space along left axillary line.',
  },
  {
    key: 'POSTERIOR_UPPER_RIGHT',
    code: 'P3',
    label: 'Right Posterior Lung',
    sub: 'Upper / Mid Lobe (T3–T4 interspace)',
    view: 'posterior',
    x: 115,
    y: 130,
    hint: 'Place diaphragm at right interscapular region, assessing symmetry.',
  },
  {
    key: 'LATERAL_RIGHT',
    code: 'P4',
    label: 'Right Lateral Chest',
    sub: 'Middle / Lower Lobe (Mid-axillary 4th–5th space)',
    view: 'lateral',
    x: 85,
    y: 195,
    hint: 'Position along right mid-axillary line for right middle lobe.',
  },
];

export default function UnifiedAuscultationStudio({
  onExportReport,
  onRecordingSaved,
  clinicianName = 'Clinician',
}) {
  const [selectedSiteKey, setSelectedSiteKey] = useState('POSTERIOR_UPPER_LEFT');
  const [inputTab, setInputTab] = useState('live');
  const [currentView, setCurrentView] = useState('posterior');
  const [patientId, setPatientId] = useState('PED-2026-08');
  const [ageGroup, setAgeGroup] = useState('TODDLER');
  const [clinicianNotes, setClinicianNotes] = useState('');

  const [siteResults, setSiteResults] = useState({});
  const [isProcessing, setIsProcessing] = useState(false);
  const [processError, setProcessError] = useState(null);

  const activeSite = SITES.find((s) => s.key === selectedSiteKey) || SITES[0];
  const activeResult = siteResults[selectedSiteKey];

  const handleProcessAudio = async (file) => {
    if (!file) return;
    setIsProcessing(true);
    setProcessError(null);

    try {
      const sqi = await evaluateAudioSQI(file);

      const formData = new FormData();
      formData.append('audio_file', file);
      if (activeSite.key) formData.append('anatomical_location', activeSite.key);
      if (patientId) formData.append('patient_pseudo_id', patientId);
      if (ageGroup) formData.append('patient_age_group', ageGroup);

      const uploadRes = await uploadAudioRecording(formData);
      if (!uploadRes.success) {
        throw new Error(uploadRes.error || `Upload failed with HTTP ${uploadRes.statusCode || 'unknown'}.`);
      }

      const rec = uploadRes.data;
      if (!rec?.id) {
        throw new Error('Server did not return a valid recording record.');
      }

      const [soundRes, diseaseRes] = await Promise.all([
        requestPrediction(rec.id),
        requestDiseasePrediction(rec.id),
      ]);

      let explRes = null;
      if (soundRes.success && soundRes.data?.id) {
        explRes = await requestExplanation(soundRes.data.id);
      }

      setSiteResults((prev) => ({
        ...prev,
        [activeSite.key]: {
          file,
          recording: rec,
          sqi,
          prediction: soundRes.data,
          diseasePrediction: diseaseRes.data,
          explanation: explRes?.data,
          timestamp: new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' }),
        },
      }));

      if (onRecordingSaved) onRecordingSaved();
    } catch (err) {
      setProcessError(err.message || 'Failed to analyze auscultation audio.');
    } finally {
      setIsProcessing(false);
    }
  };

  const handleLoadSamplePreset = async (preset) => {
    if (isProcessing) return;
    const slug = preset.code.toLowerCase().replace(/[^a-z0-9]+/g, '_');
    const fileName = `${activeSite.code.toLowerCase()}_${slug}_sample.wav`;
    const { file } = await createSampleAudioFile(preset.code, 4.2, fileName);
    await handleProcessAudio(file);
  };

  const selectSite = (site) => {
    setSelectedSiteKey(site.key);
    setCurrentView(site.view);
    setProcessError(null);
  };

  const handleNextSite = () => {
    const currentIndex = SITES.findIndex((s) => s.key === selectedSiteKey);
    const nextSite = SITES[(currentIndex + 1) % SITES.length];
    selectSite(nextSite);
  };

  const handleClearCurrentSite = () => {
    setSiteResults((prev) => {
      const copy = { ...prev };
      delete copy[selectedSiteKey];
      return copy;
    });
  };

  const computeSynthesis = () => {
    const count = Object.keys(siteResults).length;
    if (count === 0) {
      return {
        status: 'PENDING',
        urgency: 'low',
        headline: 'Auscultation In Progress',
        desc: 'Select a lung point on the chest map and record, upload, or load a sample breath sound to begin analysis.',
        details: 'No landmarks recorded yet. Complete 1–4 quadrants to synthesize regional pulmonary patterns.',
        recommendation: 'Capture posterior (P1, P3) and lateral (P2, P4) sites for full symmetry assessment.',
        color: 'var(--text-secondary)',
      };
    }

    const codeAt = (k) => normalizeSoundCode(siteResults[k]?.prediction?.predicted_class);
    const hasWheezeLeft = ['CAS', 'CAS & DAS'].includes(codeAt('POSTERIOR_UPPER_LEFT')) ||
      ['CAS', 'CAS & DAS'].includes(codeAt('LATERAL_LEFT'));
    const hasWheezeRight = ['CAS', 'CAS & DAS'].includes(codeAt('POSTERIOR_UPPER_RIGHT')) ||
      ['CAS', 'CAS & DAS'].includes(codeAt('LATERAL_RIGHT'));

    const hasCrackleLeft = ['DAS', 'CAS & DAS'].includes(codeAt('POSTERIOR_UPPER_LEFT')) ||
      ['DAS', 'CAS & DAS'].includes(codeAt('LATERAL_LEFT'));
    const hasCrackleRight = ['DAS', 'CAS & DAS'].includes(codeAt('POSTERIOR_UPPER_RIGHT')) ||
      ['DAS', 'CAS & DAS'].includes(codeAt('LATERAL_RIGHT'));

    if (hasWheezeLeft && hasWheezeRight) {
      const msg = 'Continuous musical adventitious sounds (CAS) detected across bilateral lung fields. Strong clinical correlation with pediatric asthma or acute bronchiolitis.';
      return {
        status: 'BILATERAL_WHEEZE',
        urgency: 'medium',
        headline: 'Bilateral Diffuse Wheezing (CAS)',
        desc: msg,
        details: msg,
        recommendation: 'Evaluate work of breathing, SpO2, and bronchodilator responsiveness.',
        color: '#B06000',
        bg: '#FEF7E0',
      };
    }

    if ((hasCrackleLeft && !hasCrackleRight) || (!hasCrackleLeft && hasCrackleRight)) {
      const side = hasCrackleRight ? 'Right Lung (P3/P4)' : 'Left Lung (P1/P2)';
      const msg = `Discontinuous crackles (DAS) localized asymmetrically to ${side}. Consistent with unilateral lobar consolidation or focal pneumonia.`;
      return {
        status: 'FOCAL_CRACKLE',
        urgency: 'high',
        headline: `Focal Crackles in ${side}`,
        desc: msg,
        details: msg,
        recommendation: 'Correlate with temperature, respiratory rate, and consider chest imaging.',
        color: '#C5221F',
        bg: '#FDF2F0',
      };
    }

    if (hasCrackleLeft && hasCrackleRight) {
      const msg = 'Discontinuous crackles (DAS) detected across both lung fields. Evaluate for multifocal lower respiratory infection or pneumonia.';
      return {
        status: 'BILATERAL_CRACKLE',
        urgency: 'high',
        headline: 'Bilateral Crackles (DAS) — Pneumonia Suspected',
        desc: msg,
        details: msg,
        recommendation: 'Correlate with temperature, respiratory rate, SpO2, and consider chest imaging.',
        color: '#C5221F',
        bg: '#FDF2F0',
      };
    }

    if (hasWheezeLeft || hasWheezeRight) {
      const side = hasWheezeRight ? 'Right Lung (P3/P4)' : 'Left Lung (P1/P2)';
      const msg = `Continuous wheezing (CAS) detected in ${side}. Complete remaining sites to assess bilateral involvement.`;
      return {
        status: 'LOCALIZED_WHEEZE',
        urgency: 'medium',
        headline: `Localized Wheezing in ${side} — Airway Obstruction Suspected`,
        desc: msg,
        details: msg,
        recommendation: 'Complete remaining auscultation sites and assess airway patency.',
        color: '#B06000',
        bg: '#FEF7E0',
      };
    }

    const allNormal = Object.values(siteResults).every(
      (r) => normalizeSoundCode(r.prediction?.predicted_class) === 'Normal'
    );
    if (allNormal && count >= 2) {
      const msg = 'Normal laminar vesicular respiratory sounds across all examined landmarks with no adventitious wheezes or crackles.';
      return {
        status: 'CLEAR',
        urgency: 'low',
        headline: 'Clear Vesicular Breath Sounds',
        desc: msg,
        details: msg,
        recommendation: 'Routine pediatric follow-up as clinically indicated.',
        color: '#137333',
        bg: '#E6F4EA',
      };
    }

    const fallbackMsg = 'Adventitious acoustic signatures observed. Complete remaining contralateral landmarks to refine symmetry synthesis.';
    return {
      status: 'MIXED',
      urgency: 'medium',
      headline: 'Adventitious Findings Observed',
      desc: fallbackMsg,
      details: fallbackMsg,
      recommendation: 'Record contralateral site (e.g., P1 vs P3) and document clinician auscultation notes.',
      color: '#247C78',
      bg: '#E5EFE9',
    };
  };

  const synthesis = computeSynthesis();
  const completedCount = Object.keys(siteResults).length;

  const activeCode = activeResult ? normalizeSoundCode(activeResult.prediction?.predicted_class) : null;
  const p1Code = siteResults['POSTERIOR_UPPER_LEFT']
    ? normalizeSoundCode(siteResults['POSTERIOR_UPPER_LEFT'].prediction?.predicted_class)
    : null;
  const p3Code = siteResults['POSTERIOR_UPPER_RIGHT']
    ? normalizeSoundCode(siteResults['POSTERIOR_UPPER_RIGHT'].prediction?.predicted_class)
    : null;
  const p2Code = siteResults['LATERAL_LEFT']
    ? normalizeSoundCode(siteResults['LATERAL_LEFT'].prediction?.predicted_class)
    : null;
  const p4Code = siteResults['LATERAL_RIGHT']
    ? normalizeSoundCode(siteResults['LATERAL_RIGHT'].prediction?.predicted_class)
    : null;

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
              onChange={(e) => setPatientId(e.target.value)}
              className="patient-inline-input"
              title="Click to change Patient ID"
            />
            <select
              value={ageGroup}
              onChange={(e) => setAgeGroup(e.target.value)}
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
            {SITES.map((s) => {
              const res = siteResults[s.key];
              const isSelected = selectedSiteKey === s.key;
              const predCode = res ? normalizeSoundCode(res.prediction?.predicted_class) : '';
              const cssSlug = predCode.toLowerCase().replace(/[^a-z]/g, '');

              return (
                <button
                  key={s.key}
                  type="button"
                  onClick={() => selectSite(s)}
                  className={`tracker-pill ${isSelected ? 'selected' : ''} ${res ? 'completed' : ''} ${cssSlug}`}
                  title={`${s.code} - ${s.label}${predCode ? ` (${predCode})` : ''}`}
                >
                  <span className="pill-code">{s.code}</span>
                  {res && <span className="pill-dot" />}
                </button>
              );
            })}
          </div>
          <span className="tracker-count">{completedCount}/4 Completed</span>
        </div>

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
                  minute: '2-digit',
                }),
              });
            }
          }}
          className="btn btn-primary studio-export-btn"
        >
          <Printer size={16} />
          <span>Export Clinical PDF Report</span>
        </button>
      </div>

      {/* 2. MAIN SPLIT STUDIO */}
      <div className="studio-main-grid">
        {/* LEFT COLUMN: INTERACTIVE CHEST MAP + SYMMETRY */}
        <div className="studio-map-card">
          <div className="map-card-header">
            <div>
              <h4 className="map-title">Thoracic Auscultation Map</h4>
              <p className="map-sub">Tap any landmark on the chest to auscultate that position.</p>
            </div>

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

          <div className="map-svg-wrap">
            <svg viewBox="0 0 300 320" className="studio-svg">
              <defs>
                <filter id="studio-glow" x="-20%" y="-20%" width="140%" height="140%">
                  <feGaussianBlur stdDeviation="3" result="blur" />
                  <feComposite in="SourceGraphic" in2="blur" operator="over" />
                </filter>
              </defs>

              <path
                d="M 150,15 C 130,15 110,30 85,42 C 70,50 48,80 44,115 C 40,150 48,220 54,285 C 80,295 150,298 150,298 C 150,298 220,295 246,285 C 252,220 260,150 256,115 C 252,80 230,50 215,42 C 190,30 170,15 150,15 Z"
                className="studio-silhouette"
              />
              <path
                d="M 142,65 C 120,65 92,90 90,140 C 88,190 95,240 136,252 C 142,240 144,180 142,65 Z"
                className="studio-lung-lobar"
              />
              <path
                d="M 158,65 C 180,65 208,90 210,140 C 212,190 205,240 164,252 C 158,240 156,180 158,65 Z"
                className="studio-lung-lobar"
              />

              <line x1="150" y1="40" x2="150" y2="280" className="studio-rib-guide" strokeDasharray="3 3" />
              <path d="M 100,105 Q 150,120 200,105" className="studio-rib-guide" />
              <path d="M 94,155 Q 150,175 206,155" className="studio-rib-guide" />
              <path d="M 92,205 Q 150,225 208,205" className="studio-rib-guide" />

              {SITES.map((s) => {
                const isSelected = selectedSiteKey === s.key;
                const result = siteResults[s.key];
                const rawPred = result?.prediction?.predicted_class;
                const pred = rawPred ? normalizeSoundCode(rawPred) : null;

                let fillColor = '#9BAEA6';
                if (pred === 'Normal') fillColor = '#137333';
                else if (pred === 'CAS') fillColor = '#B06000';
                else if (pred === 'DAS') fillColor = '#C5221F';
                else if (pred === 'CAS & DAS') fillColor = '#8430CE';

                return (
                  <g
                    key={s.key}
                    className={`studio-hotspot ${isSelected ? 'selected' : ''}`}
                    onClick={() => selectSite(s)}
                  >
                    {isSelected && <circle cx={s.x} cy={s.y} r="22" className="studio-hotspot-halo" />}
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
                    <text x={s.x} y={s.y} className="studio-hotspot-code">
                      {s.code}
                    </text>
                    <text x={s.x} y={s.y + 26} className="studio-hotspot-label">
                      {pred || s.code}
                    </text>
                  </g>
                );
              })}
            </svg>
          </div>

          <div className="studio-map-legend">
            <span className="legend-chip"><span className="chip-dot normal" /> Normal</span>
            <span className="legend-chip"><span className="chip-dot wheeze" /> CAS (Wheeze)</span>
            <span className="legend-chip"><span className="chip-dot crackle" /> DAS (Crackle)</span>
            <span className="legend-chip"><span className="chip-dot both" /> CAS &amp; DAS</span>
            <span className="legend-chip"><span className="chip-dot pending" /> Pending</span>
          </div>

          {/* Contralateral Lung Symmetry Strip */}
          {(p1Code || p3Code || p2Code || p4Code) && (
            <div className="symmetry-compare-box">
              <div className="symmetry-title">
                <GitCompare size={14} className="text-teal" />
                <span>Contralateral Symmetry Check</span>
              </div>
              <div className="symmetry-pairs">
                <div className="symmetry-pair-row">
                  <span>Posterior (P1 vs P3):</span>
                  <strong className="font-mono">
                    {p1Code || '—'} / {p3Code || '—'}
                  </strong>
                  {p1Code && p3Code && (
                    <span className={`sym-tag ${p1Code === p3Code ? 'sym' : 'asym'}`}>
                      {p1Code === p3Code ? 'Symmetric' : 'Asymmetric'}
                    </span>
                  )}
                </div>
                <div className="symmetry-pair-row">
                  <span>Lateral (P2 vs P4):</span>
                  <strong className="font-mono">
                    {p2Code || '—'} / {p4Code || '—'}
                  </strong>
                  {p2Code && p4Code && (
                    <span className={`sym-tag ${p2Code === p4Code ? 'sym' : 'asym'}`}>
                      {p2Code === p4Code ? 'Symmetric' : 'Asymmetric'}
                    </span>
                  )}
                </div>
              </div>
            </div>
          )}
        </div>

        {/* RIGHT COLUMN: ACTIVE AUSCULTATION WORKBENCH */}
        <div className="studio-workbench-card">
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

          {!activeResult && !isProcessing && (
            <div className="workbench-capture-box">
              {/* 1-Click Clinical Sample Presets */}
              <div className="studio-presets-bar">
                <div className="studio-presets-head">
                  <Volume2 size={14} className="text-teal" />
                  <span>Quick-Test Clinical Lung Sound Presets for {activeSite.code}:</span>
                </div>
                <div className="studio-presets-pills">
                  {CLINICAL_PRESETS.map((preset) => (
                    <button
                      key={preset.id}
                      type="button"
                      onClick={() => handleLoadSamplePreset(preset)}
                      className="studio-preset-pill"
                      title={preset.summary}
                    >
                      <span className={`preset-dot-sm dot-${preset.code.toLowerCase().replace(/[^a-z]/g, '')}`} />
                      <span>{preset.name}</span>
                      <code className="font-mono">{preset.code}</code>
                    </button>
                  ))}
                </div>
              </div>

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

              {inputTab === 'live' && (
                <div className="live-capture-embed">
                  <LiveAuscultationRecorder
                    onRecordingComplete={handleProcessAudio}
                    disabled={isProcessing}
                  />
                </div>
              )}

              {inputTab === 'upload' && (
                <div className="upload-capture-embed">
                  <input
                    type="file"
                    id="studio-file-upload"
                    accept=".wav,.flac,.ogg,.mp3"
                    style={{ display: 'none' }}
                    onChange={(e) => {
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

          {isProcessing && (
            <div className="workbench-analyzing-card">
              <Activity size={32} className="spin text-teal" />
              <h4>Extracting 128-band Mel-Spectrogram &amp; Deep Features...</h4>
              <p>Filtering Butterworth 50–2,000 Hz, running Model A &amp; Model B inference.</p>
            </div>
          )}

          {activeResult && !isProcessing && (
            <div className="workbench-result-card">
              <div className="result-headline-row">
                <div className="result-class-group">
                  <span className="result-eyebrow">Acoustic Sound Classification (Model A):</span>
                  <div className="result-badge-row">
                    <span className={`result-pred-badge ${activeCode.toLowerCase().replace(/[^a-z]/g, '')}`}>
                      {activeResult.prediction?.predicted_class}
                    </span>
                    <span className="result-conf-pill">
                      {Math.round((activeResult.prediction?.confidence_score || 0) * 100)}% Confidence
                    </span>
                  </div>
                </div>

                {activeResult.sqi && (
                  <div className={`result-sqi-badge ${activeResult.sqi.status.toLowerCase()}`}>
                    <ShieldCheck size={15} />
                    <span>SQI {activeResult.sqi.score}/100 ({activeResult.sqi.snrDb} dB SNR)</span>
                  </div>
                )}
              </div>

              {activeResult.diseasePrediction && (
                <div className="result-disease-row">
                  <Sparkles size={16} className="text-teal" />
                  <span>Pediatric Disease Screening (Model B): </span>
                  <strong>{activeResult.diseasePrediction.predicted_disease}</strong>
                  <span className="disease-conf">
                    ({Math.round((activeResult.diseasePrediction.confidence_score || 0) * 100)}% confidence)
                  </span>
                </div>
              )}

              {/* Fixed AudioPlayer prop: pass `file` */}
              {activeResult.file && (
                <div className="result-player-wrap">
                  <AudioPlayer file={activeResult.file} />
                </div>
              )}

              {/* Interactive Dark-Console Mel-Spectrogram & Grad-CAM Saliency */}
              <SpectrogramGradCamViewer
                file={activeResult.file}
                predictedClass={activeResult.prediction?.predicted_class}
                explanation={activeResult.explanation}
                compact
              />

              {/* Clinician Sign-Off Form wired to /api/v1/predictions/<id>/assessments/ */}
              <ClinicianAssessmentPanel
                predictionId={activeResult.prediction?.id}
                predictedClass={activeResult.prediction?.predicted_class}
                initialNotes={clinicianNotes}
                onSaved={(rec) => {
                  if (rec?.clinical_notes) setClinicianNotes(rec.clinical_notes);
                }}
              />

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
              onChange={(e) => setClinicianNotes(e.target.value)}
              className="synthesis-notes-input"
            />
          </div>
        </div>
      </div>
    </div>
  );
}
