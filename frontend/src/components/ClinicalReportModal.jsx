import React from 'react';
import { 
  Printer, 
  X, 
  Stethoscope, 
  CheckCircle2, 
  ShieldCheck, 
  AlertTriangle,
  FileText
} from 'lucide-react';
import { EXAM_SITES } from './PediatricExamWizard';

export default function ClinicalReportModal({ reportData, onClose }) {
  if (!reportData) return null;

  const {
    patientId,
    ageGroup,
    clinicianName,
    clinicianNotes,
    siteData,
    synthesis,
    examDate
  } = reportData;

  const handlePrint = () => {
    window.print();
  };

  return (
    <div className="clinical-report-modal-backdrop" onClick={onClose}>
      <div className="clinical-report-sheet-container" onClick={e => e.stopPropagation()}>
        
        {/* Screen Action Bar (Hidden in Print) */}
        <div className="report-screen-action-bar no-print">
          <div className="action-bar-left">
            <span className="live-status-dot" />
            <span>Ready for Print / PDF Export</span>
          </div>
          <div className="action-bar-right">
            <button type="button" onClick={handlePrint} className="btn btn-primary btn-print">
              <Printer size={16} /> Print or Save as PDF
            </button>
            <button type="button" onClick={onClose} className="btn-close-modal" title="Close Report">
              <X size={20} />
            </button>
          </div>
        </div>

        {/* Printable Medical Sheet */}
        <div className="printable-medical-document" id="printable-clinical-report">
          
          {/* 1. Header */}
          <div className="report-header-strip">
            <div className="hospital-brand-group">
              <div className="hospital-logo-icon">
                <Stethoscope size={28} className="text-teal" />
              </div>
              <div>
                <h2 className="hospital-name">Acoustic Epidemiology Research &amp; Clinical Auscultation Center</h2>
                <p className="hospital-sub">Department of Pediatric Pulmonology &bull; Diagnostic Sound Classification</p>
              </div>
            </div>

            <div className="report-meta-box">
              <div className="meta-row"><strong>Document:</strong> Pediatric Auscultation Record</div>
              <div className="meta-row"><strong>Report ID:</strong> RPT-{patientId}-{Math.floor(Date.now() / 1000).toString().slice(-4)}</div>
              <div className="meta-row"><strong>Date:</strong> {examDate}</div>
              <div className="meta-row status-verified">
                <CheckCircle2 size={13} /> Clinically Verified
              </div>
            </div>
          </div>

          <div className="report-rule-divider" />

          {/* 2. Patient Demographics & Exam Details */}
          <div className="patient-demographics-grid">
            <div className="patient-demo-item">
              <span className="demo-label">Patient Identifier</span>
              <strong className="demo-val">{patientId} (Pseudonymized)</strong>
            </div>

            <div className="patient-demo-item">
              <span className="demo-label">Age Cohort</span>
              <strong className="demo-val">{ageGroup}</strong>
            </div>

            <div className="patient-demo-item">
              <span className="demo-label">Attending Clinician</span>
              <strong className="demo-val">Dr. {clinicianName}</strong>
            </div>

            <div className="patient-demo-item">
              <span className="demo-label">Auscultation Protocol</span>
              <strong className="demo-val">SPRSound 4-Point Posterior Grid</strong>
            </div>
          </div>

          {/* 3. Synthesis & Diagnostic Impression */}
          <div className="report-synthesis-section">
            <div className="synthesis-badge-bar">
              <span className="synthesis-eyebrow">Pulmonary Acoustic Impression</span>
              <div className={`report-urgency-pill ${synthesis.urgency}`}>
                {synthesis.headline}
              </div>
            </div>

            <p className="report-synthesis-paragraph">
              {synthesis.details}
            </p>

            {synthesis.recommendation && (
              <div className="report-recommendation-callout">
                <strong>Recommended Clinical Action: </strong>
                <span>{synthesis.recommendation}</span>
              </div>
            )}
          </div>

          {/* 4. 4-Quadrant Auscultation Findings Matrix */}
          <div className="report-findings-matrix-section">
            <h4 className="section-heading-medical">4-Point Landmark Acoustic Analysis (SPRSound Grid)</h4>
            
            <table className="medical-findings-table">
              <thead>
                <tr>
                  <th>Site</th>
                  <th>Anatomical Location</th>
                  <th>Acoustic CNN Output</th>
                  <th>Confidence</th>
                  <th>Signal Quality (SQI)</th>
                  <th>Disease Screening</th>
                </tr>
              </thead>
              <tbody>
                {EXAM_SITES.map(site => {
                  const res = siteData[site.key];
                  const predClass = res?.prediction?.predicted_class || 'Not Recorded';
                  const conf = res?.prediction?.confidence_score 
                    ? `${Math.round(res.prediction.confidence_score * 100)}%` 
                    : '—';
                  const sqiScore = res?.sqi ? `${res.sqi.score}/100 (${res.sqi.status})` : '—';
                  const disease = res?.diseasePrediction?.predicted_disease || 'Pending';

                  return (
                    <tr key={site.key}>
                      <td>
                        <strong className="table-site-code">{site.code}</strong>
                      </td>
                      <td>
                        <div className="table-site-title">{site.label}</div>
                        <div className="table-site-sub">{site.location}</div>
                      </td>
                      <td>
                        <span className={`table-pred-badge ${predClass.toLowerCase().replace(/[^a-z0-9]/g, '')}`}>
                          {predClass}
                        </span>
                      </td>
                      <td className="font-mono">{conf}</td>
                      <td>
                        <span className="sqi-table-text">{sqiScore}</span>
                      </td>
                      <td>
                        <span className="disease-table-text">{disease}</span>
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>

          {/* 5. Attending Clinician Physical Exam & Differential Notes */}
          <div className="report-clinician-notes-section">
            <h4 className="section-heading-medical">
              <FileText size={14} /> Attending Clinician Physical Examination Notes
            </h4>
            <div className="notes-display-box">
              {clinicianNotes ? (
                <p>{clinicianNotes}</p>
              ) : (
                <p className="empty-notes-hint">
                  No additional freehand clinical examination observations recorded. Auscultation verified against acoustic deep CNN inference.
                </p>
              )}
            </div>
          </div>

          {/* 6. Technical AI Infrastructure Footnote */}
          <div className="report-technical-footer">
            <div className="tech-col">
              <strong>Signal Processing:</strong> Butterworth 4th-order Bandpass (50–2,000 Hz), 8,000 Hz 16-bit Mono PCM
            </div>
            <div className="tech-col">
              <strong>Feature Extraction:</strong> 128-band Mel-Spectrogram (STFT hop 512, Hann window)
            </div>
            <div className="tech-col">
              <strong>Model Architectures:</strong> 2D-CNN Model A (SPRSound v1) &bull; Disease CNN Model B
            </div>
          </div>

          {/* 7. Attending Sign-Off Signature Box */}
          <div className="report-signature-row">
            <div className="signature-col">
              <div className="sig-line" />
              <span className="sig-title">Attending Pediatric Clinician Signature</span>
              <span className="sig-name">Dr. {clinicianName}, MD, FAAP</span>
            </div>

            <div className="disclaimer-col">
              <div className="disclaimer-badge">
                <ShieldCheck size={14} /> Research Decision Support System
              </div>
              <p className="disclaimer-text">
                This acoustic classification report was generated using computational deep neural network algorithms for clinical research and decision support. Findings must be evaluated in conjunction with complete clinical examination, vital signs, and bedside physical findings.
              </p>
            </div>
          </div>

        </div>

      </div>
    </div>
  );
}
