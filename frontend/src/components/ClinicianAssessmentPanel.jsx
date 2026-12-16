import React, { useEffect, useState } from 'react';
import { CheckCircle2, ClipboardCheck, Loader2, ShieldAlert } from 'lucide-react';
import { fetchAssessmentsForPrediction, submitAssessment } from '../services/api';

const REVIEW_STATUS_OPTIONS = [
  { value: 'CONFIRMED', label: 'Clinically Confirmed (Agree)' },
  { value: 'DISCORDANT', label: 'Discordant (Override AI)' },
  { value: 'IN_REVIEW', label: 'In Review (Pending Follow-up)' },
  { value: 'INCONCLUSIVE', label: 'Inconclusive / Poor SNR' },
];

const CONCLUSION_OPTIONS = [
  { value: 'NORMAL', label: 'Normal Vesicular Breath Sounds' },
  { value: 'WHEEZING', label: 'Wheezing Present (Airway Obstruction)' },
  { value: 'CRACKLES', label: 'Crackles Present (Alveolar / Fluid)' },
  { value: 'STRIDOR', label: 'Stridor Present (Upper Airway)' },
  { value: 'RHONCHI', label: 'Rhonchi / Low-Pitched Wheeze' },
  { value: 'OTHER', label: 'Other Respiratory Anomaly' },
];

function defaultConclusionForPrediction(predictedClass) {
  const s = String(predictedClass || '').toLowerCase();
  if (s.includes('cas') && !s.includes('das')) return 'WHEEZING';
  if (s.includes('wheez')) return 'WHEEZING';
  if (s.includes('das') || s.includes('crackl')) return 'CRACKLES';
  if (s.includes('normal')) return 'NORMAL';
  return 'OTHER';
}

export default function ClinicianAssessmentPanel({
  predictionId,
  predictedClass,
  initialNotes = '',
  onSaved,
}) {
  const [reviewStatus, setReviewStatus] = useState('CONFIRMED');
  const [conclusion, setConclusion] = useState(() => defaultConclusionForPrediction(predictedClass));
  const [notes, setNotes] = useState(initialNotes);
  const [saving, setSaving] = useState(false);
  const [savedRecord, setSavedRecord] = useState(null);
  const [error, setError] = useState('');

  useEffect(() => {
    setConclusion(defaultConclusionForPrediction(predictedClass));
    setSavedRecord(null);
    setError('');
    if (!predictionId) return;
    fetchAssessmentsForPrediction(predictionId).then((res) => {
      if (res.success && Array.isArray(res.data) && res.data.length > 0) {
        const latest = res.data[0];
        setSavedRecord(latest);
        if (latest.review_status) setReviewStatus(latest.review_status);
        if (latest.reviewer_conclusion) setConclusion(latest.reviewer_conclusion);
        if (latest.clinical_notes) setNotes(latest.clinical_notes);
      }
    });
  }, [predictionId, predictedClass]);

  if (!predictionId) return null;

  const handleSubmit = async (e) => {
    e.preventDefault();
    setSaving(true);
    setError('');
    try {
      const payload = {
        review_status: reviewStatus,
        reviewer_conclusion: conclusion,
        diagnostic_agreement: reviewStatus === 'CONFIRMED',
        clinical_notes: notes.trim(),
      };
      const res = await submitAssessment(predictionId, payload);
      if (!res.success) {
        throw new Error(res.data?.detail || res.error || 'Could not save assessment.');
      }
      setSavedRecord(res.data);
      if (onSaved) onSaved(res.data);
    } catch (err) {
      setError(err.message);
    } finally {
      setSaving(false);
    }
  };

  return (
    <form className="clinician-assessment-panel" onSubmit={handleSubmit}>
      <div className="assessment-panel-head">
        <div className="assessment-title-group">
          <ClipboardCheck size={18} className="text-teal" />
          <div>
            <h4>Physician Diagnostic Sign-Off</h4>
            <span>Segregated clinical record stored independently of AI inference</span>
          </div>
        </div>
        {savedRecord && (
          <span className="badge ok">
            <CheckCircle2 size={13} /> Signed Off ({savedRecord.review_status})
          </span>
        )}
      </div>

      <div className="assessment-grid">
        <div className="assessment-field">
          <label htmlFor={`review-status-${predictionId}`}>Concordance Status</label>
          <select
            id={`review-status-${predictionId}`}
            value={reviewStatus}
            onChange={(e) => setReviewStatus(e.target.value)}
            className="meta-select"
          >
            {REVIEW_STATUS_OPTIONS.map((opt) => (
              <option key={opt.value} value={opt.value}>
                {opt.label}
              </option>
            ))}
          </select>
        </div>

        <div className="assessment-field">
          <label htmlFor={`conclusion-${predictionId}`}>Physician Acoustic Conclusion</label>
          <select
            id={`conclusion-${predictionId}`}
            value={conclusion}
            onChange={(e) => setConclusion(e.target.value)}
            className="meta-select"
          >
            {CONCLUSION_OPTIONS.map((opt) => (
              <option key={opt.value} value={opt.value}>
                {opt.label}
              </option>
            ))}
          </select>
        </div>
      </div>

      <div className="assessment-field" style={{ marginTop: 10 }}>
        <label htmlFor={`notes-${predictionId}`}>Clinical Auscultation Notes &amp; Plan</label>
        <textarea
          id={`notes-${predictionId}`}
          rows={2}
          value={notes}
          onChange={(e) => setNotes(e.target.value)}
          placeholder="Document respiratory rate, retractions, SpO2, or follow-up treatment plan..."
          className="assessment-textarea"
        />
      </div>

      {error && (
        <div className="alert alert-error" style={{ marginTop: 10 }}>
          <ShieldAlert size={15} />
          <span>{error}</span>
        </div>
      )}

      <div className="assessment-actions">
        <button type="submit" className="btn btn-primary btn-sm" disabled={saving}>
          {saving ? (
            <>
              <Loader2 size={14} className="spin" /> Saving Review...
            </>
          ) : (
            <>
              <CheckCircle2 size={14} /> {savedRecord ? 'Update Clinical Sign-Off' : 'Save Clinical Sign-Off'}
            </>
          )}
        </button>
      </div>
    </form>
  );
}
