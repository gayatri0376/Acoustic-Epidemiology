import React from 'react';
import { Link } from 'react-router-dom';
import { ArrowLeft, AudioWaveform, LogIn } from 'lucide-react';
import ClinicalCategoriesReference from '../components/ClinicalCategoriesReference';
import PipelineOverview from '../components/PipelineOverview';
import Logo from '../components/common/Logo';
import { useAuth } from '../context/AuthContext';
import { ROLE_HOME } from '../config/config';

export default function PipelinePage() {
  const { user } = useAuth();

  return (
    <div className="atlas-page-shell">
      <header className="topbar">
        <div className="who">
          <Logo />
        </div>
        <div style={{ display: 'flex', alignItems: 'center', gap: 10 }}>
          <Link to={user ? ROLE_HOME[user.role] : '/login'} className="btn btn-primary btn-sm">
            {user ? (
              <>
                <ArrowLeft size={15} /> Back to Workspace
              </>
            ) : (
              <>
                <LogIn size={15} /> Sign In to Workstation
              </>
            )}
          </Link>
        </div>
      </header>

      <main className="atlas-page-main">
        <div className="dashboard-hero-editorial" style={{ marginBottom: '2rem' }}>
          <div className="hero-editorial-content">
            <div className="hero-eyebrow">
              <AudioWaveform size={14} /> Pediatric Respiratory Research Reference
            </div>
            <h1 className="hero-title">SPRSound Acoustic Atlas &amp; 2D-CNN Pipeline</h1>
            <p className="hero-description">
              Audition synthesized normal and pathological pediatric breath sounds and inspect our five-stage Butterworth, Mel-Spectrogram, Dual-CNN, and Grad-CAM methodology.
            </p>
          </div>
        </div>

        <ClinicalCategoriesReference />
        <div style={{ height: '2.5rem' }} />
        <PipelineOverview />
      </main>
    </div>
  );
}
