import React, { useState, useEffect } from 'react';
import { 
  Stethoscope, 
  Users, 
  Clock, 
  ShieldCheck, 
  BarChart3,
  BookOpen,
  LayoutDashboard
} from 'lucide-react';
import DashboardLayout from '../../components/layout/DashboardLayout';
import WaveformMotif from '../../components/common/WaveformMotif';
import UnifiedAuscultationStudio from '../../components/UnifiedAuscultationStudio';
import ClinicalReportModal from '../../components/ClinicalReportModal';
import HistorySection from '../../components/HistorySection';
import AnalysisResults from '../../components/AnalysisResults';
import EpidemiologyAnalytics from '../../components/EpidemiologyAnalytics';
import ClinicalCategoriesReference from '../../components/ClinicalCategoriesReference';
import PipelineOverview from '../../components/PipelineOverview';
import { useAuth } from '../../context/AuthContext';
import { 
  fetchRecordings, 
  fetchActiveModel, 
  fetchActiveDiseaseModel,
  requestPrediction,
  requestDiseasePrediction,
  requestExplanation
} from '../../services/api';

const NAV = [
  { id: 'studio', label: 'Auscultation Studio', icon: Stethoscope },
  { id: 'epidemiology', label: 'Epidemiology Analytics', icon: BarChart3 },
  { id: 'history', label: 'Recordings History', icon: Users },
  { id: 'atlas', label: 'Acoustic Atlas & AI', icon: BookOpen },
  { id: 'registry', label: 'Model Intelligence', icon: LayoutDashboard },
];

export default function DoctorDashboard() {
  const { user } = useAuth();
  
  const [recordings, setRecordings] = useState([]);
  const [loadingRecordings, setLoadingRecordings] = useState(false);
  const [activeModel, setActiveModel] = useState(null);
  const [activeDiseaseModel, setActiveDiseaseModel] = useState(null);
  
  // Clinical Report Modal State
  const [reportData, setReportData] = useState(null);

  // Selected past recording for deep inspection
  const [inspectedRecordingData, setInspectedRecordingData] = useState(null);
  const [_isInspecting, setIsInspecting] = useState(false);

  // Fetch recordings and models on load
  const loadData = async () => {
    setLoadingRecordings(true);
    try {
      const recRes = await fetchRecordings();
      if (recRes.success && recRes.data) {
        setRecordings(Array.isArray(recRes.data) ? recRes.data : recRes.data.results || []);
      }
    } catch (e) {
      console.warn('Failed to load recordings', e);
    } finally {
      setLoadingRecordings(false);
    }

    try {
      const modelRes = await fetchActiveModel();
      if (modelRes.success) setActiveModel(modelRes.data);
    } catch (e) {}

    try {
      const dModelRes = await fetchActiveDiseaseModel();
      if (dModelRes.success) setActiveDiseaseModel(dModelRes.data);
    } catch (e) {}
  };

  useEffect(() => {
    loadData();
  }, []);

  // Inspect a past recording from the history list
  const handleInspectRecording = async (rec) => {
    setIsInspecting(true);
    setInspectedRecordingData(null);

    try {
      const soundRes = await requestPrediction(rec.id);
      let explRes = null;
      if (soundRes.success && soundRes.data?.id) {
        explRes = await requestExplanation(soundRes.data.id);
      }
      const disRes = await requestDiseasePrediction(rec.id);

      setInspectedRecordingData({
        recording: rec,
        prediction: soundRes.data,
        explanation: explRes?.data,
        diseasePrediction: disRes.data,
        file: { name: rec.original_filename, size: rec.file_size_bytes }
      });

      // Scroll smoothly to inspection view
      setTimeout(() => {
        document.getElementById('inspected-result')?.scrollIntoView({ behavior: 'smooth' });
      }, 100);

    } catch (err) {
      console.error('Error inspecting recording:', err);
    } finally {
      setIsInspecting(false);
    }
  };

  return (
    <DashboardLayout navItems={NAV}>
      
      {/* 1. TOP EDITORIAL WELCOME BANNER */}
      <section className="dashboard-hero-editorial" id="studio">
        <div className="hero-editorial-content">
          <div className="hero-eyebrow">
            <span className="live-status-dot" /> Clinician Auscultation &amp; Pediatric AI Workstation
          </div>
          <h1 className="hero-title">
            Pediatric Respiratory Auscultation Studio
          </h1>
          <p className="hero-description">
            Welcome, Dr. {user.name}. Auscultate pediatric landmarks P1–P4 on the interactive thoracic map with real-time waveform capture, signal quality checks, and dual deep-learning models.
          </p>
        </div>

        <div className="hero-waveform-accent">
          <WaveformMotif variant="hero" height={90} />
        </div>
      </section>

      {/* 2. THE UNIFIED AUSCULTATION STUDIO (ALL-IN-ONE SCREEN) */}
      <section className="workspace-section-container" data-view="studio" style={{ paddingTop: 0 }}>
        <UnifiedAuscultationStudio 
          clinicianName={user.name}
          onRecordingSaved={loadData}
          onExportReport={(data) => setReportData(data)}
        />
      </section>

      {/* EPIDEMIOLOGY ANALYTICS VIEW */}
      <section className="workspace-section-container" id="epidemiology">
        <div className="section-title-wrap">
          <div className="section-badge">
            <BarChart3 size={14} /> Cohort Surveillance
          </div>
          <h2>Pediatric Acoustic Epidemiology Analytics</h2>
          <p className="section-sub">
            Population-level respiratory sound prevalence across pediatric age cohorts, thoracic landmarks, and Model B disease screening.
          </p>
        </div>
        <EpidemiologyAnalytics recordings={recordings} />
      </section>

      {/* PAST RECORDING INSPECTION (SHOWN ONLY WHEN A DOCTOR SELECTS ONE FROM HISTORY) */}
      {inspectedRecordingData && (
        <section className="workspace-section-container" id="inspected-result" data-view="history">
          <div className="section-title-wrap">
            <div className="section-badge">
              <Clock size={14} /> Historical Inspection
            </div>
            <h2>Inspecting Previous Auscultation: {inspectedRecordingData.file.name}</h2>
          </div>
          <AnalysisResults 
            prediction={inspectedRecordingData.prediction}
            recording={inspectedRecordingData.recording}
            explanation={inspectedRecordingData.explanation}
            diseasePrediction={inspectedRecordingData.diseasePrediction}
            allowClinicianReview
            onReset={() => setInspectedRecordingData(null)}
          />
        </section>
      )}

      {/* 3. PATIENT AUSCULTATION REPOSITORY & HISTORY */}
      <section className="workspace-section-container" id="history">
        <div className="section-title-wrap">
          <div className="section-badge">
            <Clock size={14} /> Repository History
          </div>
          <h2>Patient Auscultation Archive</h2>
          <p className="section-sub">
            Search, filter, and re-inspect previous pediatric sound recordings and their AI predictions.
          </p>
        </div>

        <HistorySection 
          recordings={recordings}
          loading={loadingRecordings}
          onSelectRecording={handleInspectRecording}
          onAnalyzeNew={() => {
            document.getElementById('studio')?.scrollIntoView({ behavior: 'smooth' });
          }}
        />
      </section>

      {/* ATLAS & PIPELINE VIEW */}
      <section className="workspace-section-container" id="atlas">
        <ClinicalCategoriesReference />
        <div style={{ height: '2rem' }} />
        <PipelineOverview />
      </section>

      {/* 4. AI MODEL REGISTRY & ACCREDITATION */}
      <section className="workspace-section-container" id="registry">
        <div className="section-title-wrap">
          <div className="section-badge">
            <ShieldCheck size={14} /> Model Registry &amp; Architecture
          </div>
          <h2>Computational Intelligence Specifications</h2>
          <p className="section-sub">
            Verified deep neural network parameters running in this auscultation pipeline.
          </p>
        </div>

        <div className="model-registry-status-bar">
          <div className="registry-status-col">
            <span className="registry-label">Acoustic CNN (Model A)</span>
            <div className="registry-status-val">
              <span className="status-indicator-dot active" />
              <span>{activeModel?.version || 'sprsound-cnn-v1-fold0'}</span>
              <span className="pill-active">Active</span>
            </div>
            <span className="text-secondary" style={{ fontSize: '0.8rem', marginTop: 4 }}>
              128-band Mel-Spectrogram &bull; 4-Class Output (Normal, Wheezes, Crackles, Both)
            </span>
          </div>

          <div className="registry-divider" />

          <div className="registry-status-col">
            <span className="registry-label">Pediatric Disease Model (Model B)</span>
            <div className="registry-status-val">
              <span className="status-indicator-dot active" />
              <span>{activeDiseaseModel?.version || 'sprsound-disease-cnn-v2'}</span>
              <span className="pill-active">Active</span>
            </div>
            <span className="text-secondary" style={{ fontSize: '0.8rem', marginTop: 4 }}>
              Pediatric Screening &bull; Bronchitis, Pneumonia, Asthma indicators
            </span>
          </div>

          <div className="registry-divider" />

          <div className="registry-status-col">
            <span className="registry-label">Sampling Standard &amp; Preprocessing</span>
            <div className="registry-status-val">
              <strong>8,000 Hz</strong>
              <span className="text-secondary" style={{ fontSize: '0.85rem' }}>16-bit Mono PCM</span>
            </div>
            <span className="text-secondary" style={{ fontSize: '0.8rem', marginTop: 4 }}>
              Butterworth 4th-order Bandpass Filter (50 Hz – 2,000 Hz)
            </span>
          </div>
        </div>
      </section>

      {/* 5. CLINICAL REPORT PRINT & EXPORT MODAL */}
      {reportData && (
        <ClinicalReportModal 
          reportData={reportData}
          onClose={() => setReportData(null)}
        />
      )}

    </DashboardLayout>
  );
}
