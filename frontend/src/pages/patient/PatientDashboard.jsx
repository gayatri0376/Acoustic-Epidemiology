import React, { useState, useEffect } from 'react';
import { 
  LayoutDashboard, 
  UserRound, 
  ClipboardList, 
  Mic, 
  FileText, 
  RotateCcw,
  Clock,
  Sparkles,
  ShieldCheck,
  CheckCircle2,
  Info,
  Copy,
  Download,
  Eye,
  EyeOff,
  LogOut,
  CalendarDays,
  AudioLines,
  Shield,
  ArrowUpRight,
  BookOpen,
  TrendingUp
} from 'lucide-react';
import { useNavigate } from 'react-router-dom';
import DashboardLayout from '../../components/layout/DashboardLayout';
import WaveformMotif from '../../components/common/WaveformMotif';
import AudioAnalysisSection from '../../components/AudioAnalysisSection';
import AnalysisResults from '../../components/AnalysisResults';
import HistorySection from '../../components/HistorySection';
import ClinicalCategoriesReference from '../../components/ClinicalCategoriesReference';
import PipelineOverview from '../../components/PipelineOverview';
import { useAuth } from '../../context/AuthContext';
import { fetchRecordings, requestPrediction, requestExplanation, requestDiseasePrediction } from '../../services/api';
import { normalizeSoundCode } from '../../utils/acousticEngine';

const NAV = [
  { id: 'overview', label: 'Overview', icon: LayoutDashboard },
  { id: 'upload', label: 'Submit Recording', icon: Mic },
  { id: 'history', label: 'My Recordings History', icon: ClipboardList },
  { id: 'atlas', label: 'Sound Atlas & AI', icon: BookOpen },
  { id: 'profile', label: 'My Account', icon: UserRound },
];

export default function PatientDashboard() {
  const { user, logout } = useAuth();
  const navigate = useNavigate();
  const [recordings, setRecordings] = useState([]);
  const [loadingRecordings, setLoadingRecordings] = useState(false);
  const [analysisData, setAnalysisData] = useState(null);
  const [isAnalyzing, setIsAnalyzing] = useState(false);
  const [showEmail, setShowEmail] = useState(() => localStorage.getItem(`ae_show_email_${user.id}`) !== 'false');
  const [copied, setCopied] = useState(false);

  const loadData = async () => {
    setLoadingRecordings(true);
    try {
      const res = await fetchRecordings();
      if (res.success && res.data) {
        setRecordings(Array.isArray(res.data) ? res.data : res.data.results || []);
      }
    } catch (e) {
      console.warn('Failed to load user recordings', e);
    } finally {
      setLoadingRecordings(false);
    }
  };

  useEffect(() => {
    loadData();
  }, []);

  const handleAnalysisSuccess = (data) => {
    setAnalysisData(data);
    loadData();
    setTimeout(() => {
      document.getElementById('analysis-results')?.scrollIntoView({ behavior: 'smooth' });
    }, 100);
  };

  const handleInspectRecording = async (rec) => {
    setIsAnalyzing(true);
    setAnalysisData(null);
    window.dispatchEvent(new CustomEvent('dashboard:navigate', { detail: 'upload' }));
    document.getElementById('upload')?.scrollIntoView({ behavior: 'smooth' });

    try {
      const soundRes = await requestPrediction(rec.id);
      let explRes = null;
      if (soundRes.success && soundRes.data?.id) {
        explRes = await requestExplanation(soundRes.data.id);
      }
      const disRes = await requestDiseasePrediction(rec.id);

      setAnalysisData({
        recording: rec,
        prediction: soundRes.data,
        explanation: explRes?.data,
        diseasePrediction: disRes.data,
        file: { name: rec.original_filename, size: rec.file_size_bytes }
      });
    } catch (err) {
      console.error(err);
    } finally {
      setIsAnalyzing(false);
    }
  };

  const handleEmailVisibility = () => {
    setShowEmail((visible) => {
      localStorage.setItem(`ae_show_email_${user.id}`, String(!visible));
      return !visible;
    });
  };

  const handleCopyEmail = async () => {
    if (!user.email) return;
    try {
      await navigator.clipboard.writeText(user.email);
      setCopied(true);
      window.setTimeout(() => setCopied(false), 1800);
    } catch (error) {
      console.warn('Could not copy email address', error);
    }
  };

  const handleDownloadAccountSummary = () => {
    const exportData = {
      account: { id: user.id, name: user.name, email: user.email, role: user.role },
      exportedAt: new Date().toISOString(),
      recordings: recordings.map(({ id, original_filename, created_at, file_size_bytes, anatomical_location, patient_pseudo_id }) => ({
        id, filename: original_filename, createdAt: created_at, fileSizeBytes: file_size_bytes,
        anatomicalLocation: anatomical_location, researchId: patient_pseudo_id,
      })),
    };
    const blob = new Blob([JSON.stringify(exportData, null, 2)], { type: 'application/json' });
    const url = URL.createObjectURL(blob);
    const link = document.createElement('a');
    link.href = url;
    link.download = 'acoustic-epidemiology-account-summary.json';
    link.click();
    window.setTimeout(() => URL.revokeObjectURL(url), 1000);
  };

  const latestRecordingDate = recordings.reduce((latest, recording) => {
    const date = recording.created_at ? new Date(recording.created_at) : null;
    return date && !Number.isNaN(date.getTime()) && (!latest || date > latest) ? date : latest;
  }, null);
  const initials = (user.name || 'User').split(/\s+/).filter(Boolean).slice(0, 2).map((part) => part[0]).join('').toUpperCase();

  return (
    <DashboardLayout navItems={NAV}>
      
      {/* 1. HERO SECTION */}
      <section className="dashboard-hero-editorial" id="overview">
        <div className="hero-editorial-content">
          <div className="hero-eyebrow">
            <span className="live-status-dot" /> Acoustic Contributor Portal
          </div>
          <h1 className="hero-title">
            Understand respiratory sounds through intelligent acoustic analysis.
          </h1>
          <p className="hero-description">
            Welcome, {user.name}. Upload pediatric auscultation sounds for automated classification and clinician-guided review.
          </p>

          <div className="hero-actions-strip">
            <a href="#upload" className="btn btn-primary btn-large">
              <Mic size={18} /> Submit Audio Recording
            </a>
            <a href="#history" className="btn btn-secondary">
              <ClipboardList size={16} /> My Previous Uploads ({recordings.length})
            </a>
          </div>
        </div>

        <div className="hero-waveform-accent">
          <WaveformMotif variant="hero" height={100} />
        </div>
      </section>

      {/* 2. AUTHENTIC OVERVIEW STRIP (ZERO FAKE STATS) */}
      <section className="model-registry-status-bar" data-view="overview">
        <div className="registry-status-col">
          <span className="registry-label">My Uploaded Audio</span>
          <div className="registry-status-val">
            <strong>{recordings.length}</strong>
            <span className="text-secondary" style={{ fontSize: '0.85rem' }}>recordings in repository</span>
          </div>
        </div>

        <div className="registry-divider" />

        <div className="registry-status-col">
          <span className="registry-label">Account Verification</span>
          <div className="registry-status-val">
            <CheckCircle2 size={16} color="var(--status-success)" />
            <span style={{ color: 'var(--status-success)', fontWeight: 600 }}>Active / Permitted</span>
          </div>
        </div>

        <div className="registry-divider" />

        <div className="registry-status-col">
          <span className="registry-label">Data Privacy</span>
          <div className="registry-status-val">
            <ShieldCheck size={16} color="var(--accent-primary)" />
            <span style={{ fontSize: '0.875rem' }}>De-identified research storage</span>
          </div>
        </div>
      </section>

      {/* 3. SIGNATURE AUDIO UPLOAD WORKSPACE */}
      <section className="workspace-section-container" id="upload">
        <div className="section-title-wrap">
          <div className="section-badge">
            <Mic size={14} /> Submit Auscultation
          </div>
          <h2>Upload Pediatric Respiratory Recording</h2>
          <p className="section-sub">
            Submit a respiratory audio file (.wav, .flac, .ogg, or .mp3) for automated acoustic feature extraction and classification.
          </p>
        </div>

        <AudioAnalysisSection 
          onAnalysisSuccess={handleAnalysisSuccess}
          isAnalyzing={isAnalyzing}
          setIsAnalyzing={setIsAnalyzing}
          onRequireAuth={() => { logout(); navigate('/login'); }}
        />

        {analysisData && (
          <div style={{ marginTop: '2.5rem' }}>
            <AnalysisResults 
              prediction={analysisData.prediction}
              recording={analysisData.recording}
              explanation={analysisData.explanation}
              diseasePrediction={analysisData.diseasePrediction}
              file={analysisData.file}
              onReset={() => setAnalysisData(null)}
            />
          </div>
        )}
      </section>

      {/* LONGITUDINAL RECOVERY TIMELINE (VISIBLE ON OVERVIEW & HISTORY) */}
      {recordings.length > 0 && (
        <section className="workspace-section-container" data-view="overview" style={{ paddingTop: 0 }}>
          <div className="recovery-timeline-card">
            <div className="recovery-timeline-head">
              <div>
                <div className="section-badge">
                  <TrendingUp size={14} /> Longitudinal Acoustic Recovery
                </div>
                <h3>Respiratory Trend Across Submissions</h3>
              </div>
              <span className="font-mono text-secondary" style={{ fontSize: '0.8rem' }}>
                {recordings.length} checkpoints recorded
              </span>
            </div>

            <div className="recovery-timeline-track">
              {[...recordings]
                .sort((a, b) => new Date(a.created_at || 0) - new Date(b.created_at || 0))
                .slice(-5)
                .map((rec) => {
                  const code = normalizeSoundCode(rec.latest_prediction?.predicted_class || 'Normal');
                  const slug = code.toLowerCase().replace(/[^a-z]/g, '');
                  const conf = rec.latest_prediction?.confidence_score
                    ? `${Math.round(rec.latest_prediction.confidence_score * 100)}%`
                    : '—';
                  const dt = rec.created_at
                    ? new Date(rec.created_at).toLocaleDateString(undefined, { month: 'short', day: 'numeric' })
                    : 'Recent';
                  return (
                    <button
                      key={rec.id}
                      type="button"
                      className="recovery-node-card"
                      onClick={() => handleInspectRecording(rec)}
                    >
                      <span className="recovery-date font-mono">{dt}</span>
                      <span className={`recovery-class-pill cat-${slug}`}>{code}</span>
                      <span className="recovery-file">{rec.original_filename}</span>
                      <span className="recovery-conf font-mono">{conf} conf.</span>
                    </button>
                  );
                })}
            </div>
          </div>
        </section>
      )}

      {/* SOUND ATLAS & PIPELINE VIEW */}
      <section className="workspace-section-container" id="atlas">
        <ClinicalCategoriesReference />
        <div style={{ height: '2rem' }} />
        <PipelineOverview />
      </section>

      {/* 4. HISTORY SECTION */}
      <section className="workspace-section-container" id="history">
        <div className="section-title-wrap">
          <div className="section-badge">
            <Clock size={14} /> My History
          </div>
          <h2>My Respiratory Sound History</h2>
          <p className="section-sub">
            Review past audio submissions, waveforms, and automated classification findings.
          </p>
        </div>

        <HistorySection 
          recordings={recordings}
          loading={loadingRecordings}
          onSelectRecording={handleInspectRecording}
          onAnalyzeNew={() => {
            document.getElementById('upload')?.scrollIntoView({ behavior: 'smooth' });
          }}
        />
      </section>

      {/* 5. USER PROFILE INFORMATION */}
      <section className="workspace-section-container" id="profile" style={{ marginBottom: '3rem' }}>
        <div className="account-heading">
          <div>
            <div className="section-badge"><UserRound size={14} /> Account center</div>
            <h2>My Account</h2>
            <p className="section-sub">Your profile, contribution activity, and privacy tools in one place.</p>
          </div>
          <span className="account-session-pill"><span className="live-status-dot" /> Signed in</span>
        </div>

        <div className="account-profile-banner">
          <div className="account-avatar" aria-hidden="true">{initials}</div>
          <div className="account-profile-copy">
            <span className="account-kicker">Acoustic contributor</span>
            <h3>{user.name}</h3>
            <p>{showEmail ? (user.email || 'No email address on file') : 'Email hidden for privacy'}</p>
          </div>
          <span className="account-role-badge"><Shield size={15} /> {user.role}</span>
        </div>

        <div className="account-metrics-grid">
          <article className="account-metric-card">
            <span className="account-metric-icon"><AudioLines size={18} /></span>
            <span className="account-metric-label">Audio contributions</span>
            <strong>{recordings.length}</strong>
            <a href="#history">View your history <ArrowUpRight size={14} /></a>
          </article>
          <article className="account-metric-card">
            <span className="account-metric-icon"><CalendarDays size={18} /></span>
            <span className="account-metric-label">Most recent upload</span>
            <strong className="account-date-value">{latestRecordingDate ? latestRecordingDate.toLocaleDateString(undefined, { month: 'short', day: 'numeric', year: 'numeric' }) : 'No uploads yet'}</strong>
            <span className="account-metric-note">Based on your recording history</span>
          </article>
          <article className="account-metric-card">
            <span className="account-metric-icon"><ShieldCheck size={18} /></span>
            <span className="account-metric-label">Access level</span>
            <strong>Contributor</strong>
            <span className="account-metric-note">Upload and review your recordings</span>
          </article>
        </div>

        <div className="account-panels-grid">
          <article className="account-panel">
            <div className="account-panel-heading">
              <div className="account-panel-icon"><UserRound size={18} /></div>
              <div><h3>Profile details</h3><p>Identity details linked to your sign-in.</p></div>
            </div>
            <div className="account-detail-row">
              <span>Display name</span><strong>{user.name}</strong>
            </div>
            <div className="account-detail-row">
              <span>Email address</span><strong>{showEmail ? (user.email || 'Not provided') : '••••••••••••'}</strong>
            </div>
            <div className="account-detail-row">
              <span>Account role</span><strong>Acoustic Contributor</strong>
            </div>
            {user.id != null && <div className="account-detail-row">
              <span>Account ID</span><strong className="font-mono">{user.id}</strong>
            </div>}
          </article>

          <article className="account-panel account-tools-panel">
            <div className="account-panel-heading">
              <div className="account-panel-icon"><ShieldCheck size={18} /></div>
              <div><h3>Privacy &amp; account tools</h3><p>Manage what appears here and keep a copy of your data.</p></div>
            </div>
            <button className="account-tool-row" type="button" onClick={handleEmailVisibility}>
              <span className="account-tool-symbol">{showEmail ? <EyeOff size={17} /> : <Eye size={17} />}</span>
              <span className="account-tool-copy"><strong>{showEmail ? 'Hide email on this page' : 'Show email on this page'}</strong><small>Saved on this device only</small></span>
              <span className={`account-switch ${showEmail ? 'is-on' : ''}`} aria-hidden="true"><span /></span>
            </button>
            <button className="account-tool-row" type="button" onClick={handleCopyEmail} disabled={!user.email}>
              <span className="account-tool-symbol"><Copy size={17} /></span>
              <span className="account-tool-copy"><strong>{copied ? 'Email copied' : 'Copy email address'}</strong><small>{user.email || 'No email address to copy'}</small></span>
              <ArrowUpRight size={16} className="account-tool-arrow" />
            </button>
            <button className="account-tool-row" type="button" onClick={handleDownloadAccountSummary}>
              <span className="account-tool-symbol"><Download size={17} /></span>
              <span className="account-tool-copy"><strong>Download account summary</strong><small>JSON file with profile and recording metadata</small></span>
              <ArrowUpRight size={16} className="account-tool-arrow" />
            </button>
            <div className="account-privacy-note"><Info size={16} /><span>Audio files are not included in this summary. It contains the account details and recording metadata currently shown in your dashboard.</span></div>
          </article>
        </div>

        <div className="account-signout-row">
          <div><h3>Finished for now?</h3><p>Sign out of your contributor workspace on this device.</p></div>
          <button type="button" className="btn btn-secondary" onClick={async () => { await logout(); navigate('/login'); }}><LogOut size={16} /> Sign out</button>
        </div>
      </section>

    </DashboardLayout>
  );
}
