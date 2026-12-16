import React, { useState } from 'react';
import { AudioWaveform, BrainCircuit, Cpu, Eye, Filter, Sliders } from 'lucide-react';

const PIPELINE_STAGES = [
  {
    step: '01',
    title: 'Acoustic Capture & SQI',
    subtitle: 'Pediatric Auscultation',
    icon: AudioWaveform,
    badge: '8 kHz · 16-bit PCM',
    desc: 'Electronic stethoscope audio is validated for RIFF/WAV headers, minimum duration, and scored client-side via Signal Quality Index (SNR, clipping, contact seal).',
    detail: 'Binary magic-byte validation protects downstream ML pipelines from corrupted audio payloads.',
  },
  {
    step: '02',
    title: 'Zero-Phase Bandpass',
    subtitle: 'Butterworth Denoising',
    icon: Filter,
    badge: '50 Hz – 2,000 Hz',
    desc: 'A 5th-order digital Butterworth bandpass filter removes low-frequency cardiac thumps (<50 Hz) and ambient room interference (>2,000 Hz).',
    detail: 'Forward-backward filtfilt processing preserves phase relationships across wheeze harmonics.',
  },
  {
    step: '03',
    title: 'Log Mel-Spectrogram',
    subtitle: 'Time-Frequency Extraction',
    icon: Sliders,
    badge: '128 Mel Bands',
    desc: 'STFT (1024 FFT, 512 hop) converts 1D auscultation waveforms into 2D time-frequency Log-Mel energy maps normalized to [0, 1].',
    detail: 'Perceptual Mel scaling emphasizes pediatric respiratory pitch ranges between 100 Hz and 1,600 Hz.',
  },
  {
    step: '04',
    title: 'Dual 2D-CNN Inference',
    subtitle: 'Model A + Model B',
    icon: BrainCircuit,
    badge: 'Softmax Output',
    desc: 'Model A classifies sound events (Normal, CAS, DAS, CAS & DAS) while Model B screens pediatric disease patterns (Healthy, Pneumonia, Wheezing).',
    detail: 'Trained on the SPRSound pediatric pulmonary dataset with strict separation of sound vs. screening outputs.',
  },
  {
    step: '05',
    title: 'Grad-CAM Saliency',
    subtitle: 'Visual Explainability',
    icon: Eye,
    badge: 'Gradient Attribution',
    desc: 'Gradient-weighted Class Activation Mapping projects final Conv2D feature activations onto the spectrogram so clinicians can verify AI focus.',
    detail: 'Highlights decisive expiratory wheeze bands or inspiratory crackle impulses before clinician sign-off.',
  },
];

export default function PipelineOverview() {
  const [activeStep, setActiveStep] = useState('03');
  const selected = PIPELINE_STAGES.find((s) => s.step === activeStep) || PIPELINE_STAGES[0];

  return (
    <section id="methodology-section" className="pipeline-section">
      <div className="section-title-wrap">
        <div className="section-badge">
          <Cpu size={14} /> Technical Architecture
        </div>
        <h2>Acoustic Deep Learning Pipeline</h2>
        <p className="section-sub">
          Five-stage reproducible signal processing and explainable CNN workflow. Click any stage to inspect technical parameters.
        </p>
      </div>

      <div className="pipeline-cards-grid">
        {PIPELINE_STAGES.map((item) => {
          const Icon = item.icon;
          const isSelected = activeStep === item.step;
          return (
            <button
              key={item.step}
              type="button"
              onClick={() => setActiveStep(item.step)}
              className={`pipeline-stage-card ${isSelected ? 'active' : ''}`}
              id={`pipeline-step-${item.step}`}
            >
              <div className="pipeline-stage-top">
                <span className="pipeline-step-num font-mono">STAGE {item.step}</span>
                <span className="pipeline-stage-badge font-mono">{item.badge}</span>
              </div>
              <div className="pipeline-stage-icon">
                <Icon size={20} />
              </div>
              <h3>{item.title}</h3>
              <span className="pipeline-stage-sub font-mono">{item.subtitle}</span>
              <p>{item.desc}</p>
            </button>
          );
        })}
      </div>

      <div className="pipeline-detail-banner">
        <span className="font-mono detail-step-pill">STAGE {selected.step} · {selected.badge}</span>
        <strong>{selected.title}:</strong>
        <span>{selected.detail}</span>
      </div>
    </section>
  );
}
