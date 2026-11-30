import React, { useState } from 'react';
import { 
  Stethoscope, 
  CheckCircle2, 
  AlertCircle, 
  UploadCloud, 
  FileAudio, 
  ChevronRight, 
  ChevronLeft, 
  Printer, 
  RotateCcw,
  Sparkles,
  ShieldCheck,
  Activity,
  FileText,
  User,
  Info
} from 'lucide-react';
import LiveAuscultationRecorder from './LiveAuscultationRecorder';
import { evaluateAudioSQI } from '../utils/audioQuality';
import { 
  uploadAudioRecording, 
  requestPrediction, 
  requestExplanation, 
  requestDiseasePrediction 
} from '../services/api';

export const EXAM_SITES = [
  {
    key: 'POSTERIOR_UPPER_LEFT',
    code: 'P1',
    label: 'Left Posterior Lung (Upper / Mid Lobe)',
    location: 'Posterior Thorax',
    guidance: 'Place diaphragm midway between the medial border of left scapula and vertebral column (T3–T4 interspace). Instruct child to breathe gently through mouth.',
    anatomicalSiteEnum: 'POSTERIOR_UPPER_LEFT'
  },
  {
    key: 'LATERAL_LEFT',
    code: 'P2',
    label: 'Left Lateral Chest (Lingular / Lower Lobe)',
    location: 'Mid-Axillary Line',
    guidance: 'Position acoustic sensor in 5th–6th intercostal space along left mid-axillary line to auscultate lingula and left lower lobe segments.',
    anatomicalSiteEnum: 'LATERAL_LEFT'
  },
  {
    key: 'POSTERIOR_UPPER_RIGHT',
    code: 'P3',
    label: 'Right Posterior Lung (Upper / Mid Lobe)',
    location: 'Posterior Thorax',
    guidance: 'Place diaphragm at right interscapular region (T3–T4), assessing symmetry against contralateral site P1.',
    anatomicalSiteEnum: 'POSTERIOR_UPPER_RIGHT'
  },
  {
    key: 'LATERAL_RIGHT',
    code: 'P4',
    label: 'Right Lateral Chest (Middle / Lower Lobe)',
    location: 'Mid-Axillary Line',
    guidance: 'Position sensor in right 4th–5th intercostal space along mid-axillary line for right middle lobe and basal segments.',
    anatomicalSiteEnum: 'LATERAL_RIGHT'
  }
];

export default function PediatricExamWizard({ onGenerateReport, clinicianName = 'Clinician' }) {
  const [activeStep, setActiveStep] = useState(0); // 0, 1, 2, 3 (sites), 4 (synthesis)
  const [patientId, setPatientId] = useState('PED-' + Math.floor(1000 + Math.random() * 9000));
  const [ageGroup, setAgeGroup] = useState('TODDLER');
  const [clinicianNotes, setClinicianNotes] = useState('');
  
  // Results per site: { [siteKey]: { file, sqi, prediction, diseasePrediction, explanation, isProcessing, error } }
  const [siteData, setSiteData] = useState({});
  const [activeInputMode, setActiveInputMode] = useState('live'); // 'live' | 'upload'
  const [isProcessingCurrent, setIsProcessingCurrent] = useState(false);
  const [stepError, setStepError] = useState(null);

  const currentSite = EXAM_SITES[activeStep] || null;

  // Process audio for the current site
  const processAudioForSite = async (file, siteObj) => {
    if (!file) return;
    setIsProcessingCurrent(true);
    setStepError(null);

    try {
      // 1. Evaluate Signal Quality Index
      const sqiResult = await evaluateAudioSQI(file);

      // 2. Upload to backend
      const formData = new FormData();
      formData.append('audio_file', file);
      if (siteObj.anatomicalSiteEnum) formData.append('anatomical_location', siteObj.anatomicalSiteEnum);
      if (patientId) formData.append('patient_pseudo_id', patientId);
      if (ageGroup) formData.append('patient_age_group', ageGroup);

      const uploadRes = await uploadAudioRecording(formData);

      if (!uploadRes.success) {
        throw new Error(uploadRes.error || 'Audio upload failed');
      }

      const rec = uploadRes.data;

      // 3. Request predictions
      const soundRes = await requestPrediction(rec.id);
      let explRes = null;
      if (soundRes.success && soundRes.data?.id) {
        explRes = await requestExplanation(soundRes.data.id);
      }
      const disRes = await requestDiseasePrediction(rec.id);

      // Save into state
      setSiteData(prev => ({
        ...prev,
        [siteObj.key]: {
          recording: rec,
          file,
          sqi: sqiResult,
          prediction: soundRes.data,
          diseasePrediction: disRes.data,
          explanation: explRes?.data,
          timestamp: new Date().toISOString()
        }
      }));

    } catch (err) {
      console.error('Error during site auscultation processing:', err);
      setStepError(err.message || 'Failed to analyze auscultation audio.');
    } finally {
      setIsProcessingCurrent(false);
    }
  };

  // Synthesis computation
  const computeSynthesis = () => {
    const results = Object.values(siteData);
    if (results.length === 0) {
      return {
        headline: 'Examination Incomplete',
        details: 'Record at least one thoracic landmark to compute pulmonary synthesis.',
        urgency: 'low',
        pattern: 'INCOMPLETE'
      };
    }

    const soundClasses = results.map(r => r.prediction?.predicted_class).filter(Boolean);
    const hasWheezeLeft = ['Wheezes', 'Both'].includes(siteData['POSTERIOR_UPPER_LEFT']?.prediction?.predicted_class) ||
                          ['Wheezes', 'Both'].includes(siteData['LATERAL_LEFT']?.prediction?.predicted_class);
    const hasWheezeRight = ['Wheezes', 'Both'].includes(siteData['POSTERIOR_UPPER_RIGHT']?.prediction?.predicted_class) ||
                           ['Wheezes', 'Both'].includes(siteData['LATERAL_RIGHT']?.prediction?.predicted_class);

    const hasCrackleLeft = ['Crackles', 'Both'].includes(siteData['POSTERIOR_UPPER_LEFT']?.prediction?.predicted_class) ||
                           ['Crackles', 'Both'].includes(siteData['LATERAL_LEFT']?.prediction?.predicted_class);
    const hasCrackleRight = ['Crackles', 'Both'].includes(siteData['POSTERIOR_UPPER_RIGHT']?.prediction?.predicted_class) ||
                            ['Crackles', 'Both'].includes(siteData['LATERAL_RIGHT']?.prediction?.predicted_class);

    // Bilateral wheezing -> asthma / bronchiolitis
    if (hasWheezeLeft && hasWheezeRight) {
      return {
        headline: 'Bilateral Diffuse Wheezing Pattern',
        details: 'Continuous adventitious sounds detected across both left and right lung fields. Clinical pattern correlates strongly with generalized airway narrowing, bronchospasm, pediatric asthma exacerbation, or acute viral bronchiolitis.',
        urgency: 'high',
        pattern: 'BILATERAL_WHEEZE',
        recommendation: 'Evaluate response to inhaled bronchodilator (e.g. salbutamol). Monitor SpO2 and work of breathing.'
      };
    }

    // Focal crackles -> lobar consolidation
    if ((hasCrackleLeft && !hasCrackleRight) || (!hasCrackleLeft && hasCrackleRight)) {
      const affectedSide = hasCrackleRight ? 'Right Hemithorax (P3/P4)' : 'Left Hemithorax (P1/P2)';
      return {
        headline: `Focal Unilateral Crackles — ${affectedSide}`,
        details: `Discontinuous non-musical explosive crackles localized predominantly to ${affectedSide} without contralateral symmetry. Strongly suggestive of localized alveolar exudate, lobar consolidation, or focal pneumonia.`,
        urgency: 'high',
        pattern: 'FOCAL_CRACKLE',
        recommendation: 'Correlate with temperature, inflammatory markers, and chest radiography if clinically indicated.'
      };
    }

    // Bilateral crackles
    if (hasCrackleLeft && hasCrackleRight) {
      return {
        headline: 'Bilateral Discontinuous Crackles',
        details: 'Fine or coarse crackles detected bilaterally across posterior pulmonary bases. Consistent with bronchopneumonia, extensive dependent atelectasis, or fluid transudation.',
        urgency: 'high',
        pattern: 'BILATERAL_CRACKLE',
        recommendation: 'Assess respiratory effort and consider pediatric antibiotic stewardship protocol.'
      };
    }

    // All normal
    if (soundClasses.every(c => c === 'Normal')) {
      return {
        headline: 'Clear Bilateral Vesicular Breath Sounds',
        details: 'No continuous (wheeze) or discontinuous (crackle) adventitious sounds detected across evaluated pediatric thoracic auscultation points. Acoustic profile indicates open airways and clear parenchymal fields.',
        urgency: 'normal',
        pattern: 'NORMAL',
        recommendation: 'Routine follow-up. Continue standard pediatric monitoring.'
      };
    }

    return {
      headline: 'Mixed Adventitious Breath Sounds',
      details: 'Combination of intermittent acoustic signals observed across landmarks. Clinical correlation with physical exam recommended.',
      urgency: 'moderate',
      pattern: 'MIXED',
      recommendation: 'Repeat auscultation following airway clearance or coughing maneuver.'
    };
  };

  const completedCount = Object.keys(siteData).length;
  const synthesis = computeSynthesis();

  return (
    <div className="pediatric-exam-wizard-card">
      
      {/* 1. Header with Patient Information Strip */}
      <div className="wizard-header">
        <div className="wizard-title-group">
          <div className="wizard-badge">
            <Stethoscope size={14} /> Full Pediatric Auscultation Protocol
          </div>
          <h3 className="wizard-title">4-Point Thoracic Auscultation Examination</h3>
          <p className="wizard-sub">
            Systematic auscultation protocol across SPRSound landmarks P1–P4 with real-time signal quality validation and regional pulmonary synthesis.
          </p>
        </div>

        {/* Patient Demographics Meta */}
        <div className="patient-demographics-strip">
          <div className="demographic-field">
            <label><User size={13} /> Patient ID</label>
            <input 
              type="text" 
              value={patientId} 
              onChange={e => setPatientId(e.target.value)}
              className="demographic-input"
            />
          </div>

          <div className="demographic-field">
            <label>Age Category</label>
            <select 
              value={ageGroup} 
              onChange={e => setAgeGroup(e.target.value)}
              className="demographic-select"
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
      </div>

      {/* 2. Step Navigation Bar */}
      <div className="wizard-stepper-bar">
        {EXAM_SITES.map((site, idx) => {
          const isDone = !!siteData[site.key];
          const isCurrent = activeStep === idx;
          const pred = siteData[site.key]?.prediction?.predicted_class;

          return (
            <button
              key={site.key}
              type="button"
              onClick={() => setActiveStep(idx)}
              className={`stepper-node-btn ${isCurrent ? 'current' : ''} ${isDone ? 'completed' : ''}`}
            >
              <div className="node-circle">
                {isDone ? (
                  <span className={`node-pred-badge ${pred?.toLowerCase() || 'done'}`}>
                    {site.code}
                  </span>
                ) : (
                  <span>{site.code}</span>
                )}
              </div>
              <div className="node-label">
                <span className="node-code">{site.code}</span>
                <span className="node-name">{site.location}</span>
              </div>
            </button>
          );
        })}

        {/* Final Synthesis Step Node */}
        <button
          type="button"
          onClick={() => setActiveStep(4)}
          className={`stepper-node-btn synthesis-node ${activeStep === 4 ? 'current' : ''} ${completedCount === 4 ? 'all-done' : ''}`}
        >
          <div className="node-circle">
            <Sparkles size={16} />
          </div>
          <div className="node-label">
            <span className="node-code">Summary</span>
            <span className="node-name">Synthesis &amp; PDF</span>
          </div>
        </button>
      </div>

      {/* 3. ACTIVE AUSCULTATION STEP WORKSPACE */}
      {activeStep < 4 && currentSite && (
        <div className="wizard-active-site-workspace">
          
          <div className="active-site-banner">
            <div className="site-banner-left">
              <span className="active-site-code-pill">{currentSite.code}</span>
              <div>
                <h4 className="active-site-heading">{currentSite.label}</h4>
                <p className="active-site-instruction">
                  <Info size={14} className="text-teal" /> {currentSite.guidance}
                </p>
              </div>
            </div>

            {siteData[currentSite.key] && (
              <div className="site-done-indicator">
                <CheckCircle2 size={18} color="var(--status-success)" />
                <span>Captured &amp; Evaluated</span>
              </div>
            )}
          </div>

          {stepError && (
            <div className="alert alert-error" style={{ marginBottom: '1rem' }}>
              <AlertCircle size={16} />
              <span>{stepError}</span>
            </div>
          )}

          {/* Mode Switcher: Live Recording vs File Upload */}
          <div className="auscultation-input-mode-tabs" style={{ marginTop: '1rem' }}>
            <button
              type="button"
              className={`mode-tab-btn ${activeInputMode === 'live' ? 'active' : ''}`}
              onClick={() => setActiveInputMode('live')}
            >
              <Stethoscope size={16} />
              <span>Record Live Stethoscope at {currentSite.code}</span>
              <span className="live-pill">Live</span>
            </button>
            <button
              type="button"
              className={`mode-tab-btn ${activeInputMode === 'upload' ? 'active' : ''}`}
              onClick={() => setActiveInputMode('upload')}
            >
              <UploadCloud size={16} />
              <span>Upload Audio File for {currentSite.code}</span>
            </button>
          </div>

          {/* Live Recording Interface */}
          {activeInputMode === 'live' && (
            <div className="wizard-recorder-wrapper">
              <LiveAuscultationRecorder 
                disabled={isProcessingCurrent}
                onRecordingComplete={(wavFile) => processAudioForSite(wavFile, currentSite)}
              />
            </div>
          )}

          {/* File Upload Interface */}
          {activeInputMode === 'upload' && (
            <div className="wizard-upload-dropzone">
              <input
                type="file"
                id={`file-input-${currentSite.key}`}
                accept=".wav,.flac,.ogg,.mp3"
                style={{ display: 'none' }}
                onChange={(e) => {
                  if (e.target.files?.[0]) {
                    processAudioForSite(e.target.files[0], currentSite);
                  }
                }}
              />
              <label htmlFor={`file-input-${currentSite.key}`} className="upload-dropzone-label">
                <FileAudio size={36} className="text-teal" />
                <span className="dropzone-text">Click to choose audio file for landmark {currentSite.code}</span>
                <span className="dropzone-sub">WAV, FLAC, MP3 up to 25MB (automatically resampled to 8kHz)</span>
              </label>
            </div>
          )}

          {/* In-Progress Loader */}
          {isProcessingCurrent && (
            <div className="wizard-processing-overlay">
              <div className="spinner-wrap">
                <Activity size={24} className="spin text-teal" />
                <span>Running Butterworth Filter, 128-band Mel-Spectrogram &amp; Dual CNNs...</span>
              </div>
            </div>
          )}

          {/* Site Evaluation Result Card */}
          {siteData[currentSite.key] && (
            <div className="site-evaluated-card">
              <div className="evaluated-top">
                <div className="evaluated-class-badge">
                  <span className="badge-label">AI Sound Classification:</span>
                  <strong className={`pred-pill ${siteData[currentSite.key].prediction?.predicted_class?.toLowerCase()}`}>
                    {siteData[currentSite.key].prediction?.predicted_class}
                  </strong>
                  <span className="confidence-pill">
                    {Math.round((siteData[currentSite.key].prediction?.confidence_score || 0) * 100)}% Confidence
                  </span>
                </div>

                {/* Signal Quality Index (SQI) Badge */}
                {siteData[currentSite.key].sqi && (
                  <div className={`sqi-status-badge ${siteData[currentSite.key].sqi.status.toLowerCase()}`}>
                    <ShieldCheck size={14} />
                    <span>SQI {siteData[currentSite.key].sqi.score}/100: {siteData[currentSite.key].sqi.label}</span>
                  </div>
                )}
              </div>

              {/* Disease Model Note */}
              {siteData[currentSite.key].diseasePrediction && (
                <div className="evaluated-disease-sub">
                  <span>Pediatric Screening Indicator: </span>
                  <strong>{siteData[currentSite.key].diseasePrediction.predicted_disease}</strong>
                  <span className="text-secondary"> (Research screening model)</span>
                </div>
              )}
            </div>
          )}

          {/* Navigation Controls */}
          <div className="wizard-step-controls">
            <button
              type="button"
              className="btn btn-secondary"
              disabled={activeStep === 0}
              onClick={() => setActiveStep(prev => Math.max(0, prev - 1))}
            >
              <ChevronLeft size={16} /> Previous Landmark
            </button>

            <button
              type="button"
              className="btn btn-primary"
              onClick={() => setActiveStep(prev => prev + 1)}
            >
              {activeStep === 3 ? 'Review Multi-Site Synthesis' : `Proceed to Site ${EXAM_SITES[activeStep + 1]?.code}`}
              <ChevronRight size={16} />
            </button>
          </div>

        </div>
      )}

      {/* 4. FINAL MULTI-SITE SYNTHESIS & REPORT REVIEW */}
      {activeStep === 4 && (
        <div className="wizard-synthesis-workspace">
          
          <div className="synthesis-summary-card">
            <div className="synthesis-header">
              <div style={{ display: 'flex', alignItems: 'center', gap: 10 }}>
                <Sparkles size={24} className="text-teal" />
                <div>
                  <h4 style={{ margin: 0, fontSize: '1.25rem' }}>Regional Pulmonary Auscultation Synthesis</h4>
                  <p style={{ margin: '4px 0 0', fontSize: '0.85rem', color: 'var(--text-secondary)' }}>
                    Synthesized from {completedCount} of 4 pediatric chest auscultation landmarks.
                  </p>
                </div>
              </div>

              <div className={`urgency-pill ${synthesis.urgency}`}>
                {synthesis.headline}
              </div>
            </div>

            <div className="synthesis-body">
              <p className="synthesis-details-text">{synthesis.details}</p>
              
              {synthesis.recommendation && (
                <div className="synthesis-recommendation-box">
                  <strong>Clinical Guidance: </strong>
                  <span>{synthesis.recommendation}</span>
                </div>
              )}
            </div>
          </div>

          {/* 4-Quadrant Matrix Summary */}
          <div className="quadrant-matrix-grid">
            {EXAM_SITES.map(site => {
              const res = siteData[site.key];
              const predClass = res?.prediction?.predicted_class || 'Not Recorded';

              return (
                <div key={site.key} className={`matrix-site-cell ${res ? 'captured' : 'empty'}`}>
                  <div className="matrix-cell-header">
                    <span className="site-mini-code">{site.code}</span>
                    <span className="site-mini-label">{site.label}</span>
                  </div>
                  <div className="matrix-cell-body">
                    <strong className={`cell-pred-label ${predClass.toLowerCase()}`}>
                      {predClass}
                    </strong>
                    {res?.sqi && (
                      <span className="cell-sqi-text">SQI: {res.sqi.score}/100 ({res.sqi.status})</span>
                    )}
                  </div>
                </div>
              );
            })}
          </div>

          {/* Clinician Observations Note */}
          <div className="clinician-exam-notes-box">
            <label htmlFor="exam-clinician-notes">
              <FileText size={15} /> Attending Clinician Auscultation Observations:
            </label>
            <textarea
              id="exam-clinician-notes"
              rows={3}
              value={clinicianNotes}
              onChange={e => setClinicianNotes(e.target.value)}
              placeholder="Document respiratory rate, pediatric retractions, stridor, or response to bronchodilators..."
              className="input-textarea"
            />
          </div>

          {/* Actions: Generate Hospital Report & Reset */}
          <div className="synthesis-action-bar">
            <button
              type="button"
              className="btn btn-secondary"
              onClick={() => setActiveStep(0)}
            >
              <RotateCcw size={15} /> Re-inspect Sites
            </button>

            <button
              type="button"
              className="btn btn-primary btn-large export-report-btn"
              onClick={() => {
                if (onGenerateReport) {
                  onGenerateReport({
                    patientId,
                    ageGroup,
                    clinicianName,
                    clinicianNotes,
                    siteData,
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
            >
              <Printer size={18} />
              <span>Generate Clinical Examination Report (PDF)</span>
            </button>
          </div>

        </div>
      )}

    </div>
  );
}
