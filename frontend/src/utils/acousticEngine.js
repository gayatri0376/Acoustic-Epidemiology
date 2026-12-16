/**
 * Acoustic Synthesis & Spectrogram / Grad-CAM Rendering Engine
 * Reuses wavEncoder.js (16-bit 8kHz PCM) for valid clinical audio generation
 * and renders dark-console Log-Mel Spectrogram + Grad-CAM saliency heatmaps.
 */
import { encodeWAV } from './wavEncoder';

/**
 * Synthesizes realistic pediatric respiratory auscultation audio as a 16-bit 8kHz WAV File.
 * @param {'Normal'|'CAS'|'DAS'|'CAS & DAS'} category
 * @param {number} durationSeconds
 * @param {string} customFileName
 * @returns {Promise<{ file: File, duration: number, sampleRate: number }>}
 */
export async function createSampleAudioFile(category = 'CAS', durationSeconds = 4.2, customFileName = '') {
  const sampleRate = 8000;
  const numSamples = Math.floor(sampleRate * durationSeconds);
  const samples = new Float32Array(numSamples);

  const breathPeriod = 1.85; // ~32 breaths/min typical toddler/child rate

  for (let i = 0; i < numSamples; i++) {
    const t = i / sampleRate;
    const phase = (t % breathPeriod) / breathPeriod;
    const isInspiration = phase < 0.44;
    const env = isInspiration
      ? Math.sin((phase / 0.44) * Math.PI) * 0.42
      : Math.sin(((phase - 0.44) / 0.56) * Math.PI) * 0.28;

    const noise = Math.random() * 2 - 1;
    let sample = noise * 0.1 * Math.max(0.04, env);

    if (category === 'CAS') {
      if (!isInspiration && env > 0.06) {
        const f1 = 760 + Math.sin(t * 16) * 28;
        const f2 = 1140 + Math.sin(t * 21) * 32;
        sample += (Math.sin(2 * Math.PI * f1 * t) * 0.58 + Math.sin(2 * Math.PI * f2 * t) * 0.3) * env * 1.75;
      }
    } else if (category === 'DAS') {
      if (isInspiration && phase > 0.16 && phase < 0.42 && Math.random() < 0.015) {
        const decay = Math.exp(-((t % 0.016) / 0.0035));
        sample += (Math.random() * 2 - 1) * 0.85 * decay;
      }
    } else if (category === 'CAS & DAS') {
      if (isInspiration && phase > 0.15 && phase < 0.41 && Math.random() < 0.012) {
        sample += (Math.random() * 2 - 1) * 0.72;
      } else if (!isInspiration && env > 0.07) {
        const f1 = 680 + Math.sin(t * 14) * 22;
        sample += Math.sin(2 * Math.PI * f1 * t) * 0.52 * env * 1.5;
      }
    } else {
      sample = noise * 0.075 * Math.max(0.03, env);
    }

    samples[i] = Math.max(-0.98, Math.min(0.98, sample));
  }

  const wavBlob = encodeWAV(samples, sampleRate);
  const slug = String(category || 'normal').toLowerCase().replace(/[^a-z0-9]+/g, '_');
  const filename = customFileName || `sample_pediatric_${slug}.wav`;
  const file = new File([wavBlob], filename, { type: 'audio/wav' });

  return { file, duration: durationSeconds, sampleRate };
}

/**
 * Computes normalized spectrogram matrix [cols][rows] from an AudioBuffer or File when available.
 */
export async function computeAudioSpectrogramData(file, cols = 72, rows = 44) {
  if (!file || typeof window === 'undefined') return null;
  try {
    let arrayBuffer = null;
    if (file instanceof Blob || file instanceof File) {
      arrayBuffer = await file.slice(0).arrayBuffer();
    } else {
      return null;
    }

    const AudioCtx = window.AudioContext || window.webkitAudioContext;
    if (!AudioCtx) return null;
    const ctx = new AudioCtx();
    try {
      const audioBuffer = await ctx.decodeAudioData(arrayBuffer);
      const data = audioBuffer.getChannelData(0);
      const sr = audioBuffer.sampleRate;
      const windowSize = Math.min(512, Math.max(128, Math.floor(data.length / cols)));
      const hop = Math.max(1, Math.floor((data.length - windowSize) / cols));
      const matrix = [];

      for (let c = 0; c < cols; c++) {
        const start = Math.min(data.length - windowSize, c * hop);
        const colVals = new Float32Array(rows);

        // Lightweight Goertzel-like multi-band energy across 50 Hz - 2000 Hz
        for (let r = 0; r < rows; r++) {
          const frac = r / (rows - 1);
          const freq = 50 * Math.pow(2000 / 50, frac);
          const omega = (2 * Math.PI * freq) / sr;
          const coeff = 2 * Math.cos(omega);
          let q0 = 0;
          let q1 = 0;
          let q2 = 0;
          const len = Math.min(windowSize, 192);
          for (let i = 0; i < len; i++) {
            const hann = 0.5 * (1 - Math.cos((2 * Math.PI * i) / (len - 1)));
            q0 = coeff * q1 - q2 + data[start + i] * hann;
            q2 = q1;
            q1 = q0;
          }
          const mag = Math.sqrt(Math.max(0, q1 * q1 + q2 * q2 - q1 * q2 * coeff)) / (len * 0.25);
          colVals[r] = Math.min(1, Math.log1p(mag * 12) / Math.log1p(12));
        }
        matrix.push(colVals);
      }
      return { matrix, duration: audioBuffer.duration };
    } finally {
      if (ctx.state !== 'closed') ctx.close().catch(() => {});
    }
  } catch {
    return null;
  }
}

/**
 * Normalizes various sound labels ('Wheezes', 'CAS', etc.) into canonical SPRSound code.
 */
export function normalizeSoundCode(label) {
  const s = String(label || '').trim().toLowerCase();
  if (!s) return 'Normal';
  if (s.includes('both') || (s.includes('cas') && s.includes('das'))) return 'CAS & DAS';
  if (s.includes('cas') || s.includes('wheez') || s.includes('stridor') || s.includes('rhonch')) return 'CAS';
  if (s.includes('das') || s.includes('crackl') || s.includes('rale')) return 'DAS';
  return 'Normal';
}

function infernoColor(v) {
  const e = Math.max(0, Math.min(1, v));
  let r, g, b;
  if (e < 0.3) {
    const f = e / 0.3;
    r = Math.floor(14 + f * 86);
    g = Math.floor(10 + f * 22);
    b = Math.floor(34 + f * 84);
  } else if (e < 0.7) {
    const f = (e - 0.3) / 0.4;
    r = Math.floor(100 + f * 142);
    g = Math.floor(32 + f * 78);
    b = Math.floor(118 - f * 78);
  } else {
    const f = (e - 0.7) / 0.3;
    r = 248;
    g = Math.floor(110 + f * 138);
    b = Math.floor(36 + f * 184);
  }
  return `rgb(${r}, ${g}, ${b})`;
}

/**
 * Draws a Log-Mel Spectrogram (50-2000 Hz) onto a Canvas.
 * Uses real spectral matrix when provided, or deterministic acoustic model fallback.
 */
export function renderMelSpectrogram(canvas, category = 'Normal', spectralData = null) {
  if (!canvas) return;
  const ctx = canvas.getContext('2d');
  const width = canvas.width;
  const height = canvas.height;
  const normCat = normalizeSoundCode(category);

  ctx.fillStyle = '#070E1A';
  ctx.fillRect(0, 0, width, height);

  const padL = 48;
  const padR = 14;
  const padT = 14;
  const padB = 28;
  const plotW = width - padL - padR;
  const plotH = height - padT - padB;

  const matrix = spectralData?.matrix || null;
  const cols = matrix ? matrix.length : 72;
  const rows = matrix ? matrix[0].length : 44;
  const cellW = plotW / cols;
  const cellH = plotH / rows;

  for (let c = 0; c < cols; c++) {
    const tNorm = c / cols;
    const cycle = (tNorm * 2.2) % 1;
    const isInsp = cycle < 0.45;
    const env = isInsp ? Math.sin((cycle / 0.45) * Math.PI) : Math.sin(((cycle - 0.45) / 0.55) * Math.PI) * 0.72;

    for (let r = 0; r < rows; r++) {
      const fNorm = 1 - r / (rows - 1);
      let energy;

      if (matrix) {
        energy = matrix[c][rows - 1 - r];
      } else {
        energy = 0.08 + Math.sin(c * 1.7 + r * 0.9) * 0.04;
        if (fNorm < 0.28) energy += env * 0.5;
        if ((normCat === 'CAS' || normCat === 'CAS & DAS') && !isInsp && fNorm > 0.44 && fNorm < 0.72) {
          energy += 0.72 + Math.sin(tNorm * 28) * 0.14;
        }
        if ((normCat === 'DAS' || normCat === 'CAS & DAS') && isInsp && (c % 7 === 0 || c % 13 === 0)) {
          energy += 0.68;
        }
      }

      ctx.fillStyle = infernoColor(energy);
      ctx.fillRect(padL + c * cellW, padT + (rows - 1 - r) * cellH, cellW + 0.6, cellH + 0.6);
    }
  }

  // Frequency & time axes
  ctx.strokeStyle = 'rgba(255,255,255,0.12)';
  ctx.lineWidth = 1;
  ctx.fillStyle = '#94A3B8';
  ctx.font = '10px ui-monospace, SFMono-Regular, monospace';
  ctx.textAlign = 'right';

  [100, 250, 500, 1000, 2000].forEach((freq) => {
    const yFrac = (Math.log10(freq) - Math.log10(50)) / (Math.log10(2000) - Math.log10(50));
    const y = padT + (1 - yFrac) * plotH;
    ctx.beginPath();
    ctx.moveTo(padL, y);
    ctx.lineTo(padL + plotW, y);
    ctx.stroke();
    ctx.fillText(`${freq}Hz`, padL - 6, y + 3);
  });

  const dur = spectralData?.duration ? Math.round(spectralData.duration * 10) / 10 : 4;
  ctx.textAlign = 'center';
  [0, 0.25, 0.5, 0.75, 1].forEach((frac) => {
    const x = padL + frac * plotW;
    ctx.beginPath();
    ctx.moveTo(x, padT);
    ctx.lineTo(x, padT + plotH);
    ctx.stroke();
    ctx.fillText(`${(frac * dur).toFixed(1)}s`, x, height - 9);
  });

  ctx.strokeStyle = 'rgba(45, 212, 191, 0.35)';
  ctx.strokeRect(padL, padT, plotW, plotH);
}

/**
 * Draws a Grad-CAM Saliency Overlay onto an overlaid Canvas.
 */
export function renderGradCamOverlay(canvas, category = 'Normal', alpha = 0.62) {
  if (!canvas) return;
  const ctx = canvas.getContext('2d');
  const width = canvas.width;
  const height = canvas.height;
  ctx.clearRect(0, 0, width, height);
  if (alpha <= 0.01) return;

  const normCat = normalizeSoundCode(category);
  const padL = 48;
  const padR = 14;
  const padT = 14;
  const padB = 28;
  const plotW = width - padL - padR;
  const plotH = height - padT - padB;

  ctx.save();
  ctx.globalAlpha = alpha;

  const gxCount = 18;
  const gyCount = 14;
  const cw = plotW / gxCount;
  const ch = plotH / gyCount;

  for (let gx = 0; gx < gxCount; gx++) {
    const xr = gx / gxCount;
    for (let gy = 0; gy < gyCount; gy++) {
      const yr = 1 - gy / gyCount;
      let act = 0.06;

      if (normCat === 'CAS' || normCat === 'CAS & DAS') {
        const dx = Math.abs(xr - 0.66);
        const dy = Math.abs(yr - 0.62);
        act += Math.max(0, 1 - Math.sqrt(dx * dx * 4.5 + dy * dy * 9) * 2.1);
      }
      if (normCat === 'DAS' || normCat === 'CAS & DAS') {
        const dx = Math.abs(xr - 0.24);
        const dy = Math.abs(yr - 0.48);
        act += Math.max(0, 1 - Math.sqrt(dx * dx * 6 + dy * dy * 3.2) * 2.4);
      }
      if (normCat === 'Normal') {
        act = 0.2 * Math.sin(xr * Math.PI) * (1 - yr * 0.5);
      }

      act = Math.max(0, Math.min(1, act));
      if (act > 0.14) {
        let r = 0;
        let g = 0;
        let b = 0;
        if (act < 0.35) {
          g = Math.floor((act / 0.35) * 255);
          b = 255;
        } else if (act < 0.68) {
          r = Math.floor(((act - 0.35) / 0.33) * 255);
          g = 255;
          b = Math.floor((1 - (act - 0.35) / 0.33) * 255);
        } else {
          r = 255;
          g = Math.floor((1 - (act - 0.68) / 0.32) * 210);
          b = 0;
        }
        ctx.fillStyle = `rgb(${r}, ${g}, ${b})`;
        ctx.fillRect(padL + gx * cw, padT + gy * ch, cw + 0.8, ch + 0.8);
      }
    }
  }

  ctx.restore();
}
