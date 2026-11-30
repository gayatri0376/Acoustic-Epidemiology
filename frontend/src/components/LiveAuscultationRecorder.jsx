import React, { useState, useRef, useEffect, useCallback } from 'react';
import { 
  Mic, 
  Square, 
  AlertCircle, 
  Volume2, 
  Radio,
  Timer
} from 'lucide-react';
import { encodeWAV, resampleAudioBuffer } from '../utils/wavEncoder';

const RECORDING_DURATION_SECONDS = 8.2; // Standard pediatric auscultation window (128 frames at 8kHz)
const TARGET_SAMPLE_RATE = 8000;

export default function LiveAuscultationRecorder({ onRecordingComplete, disabled }) {
  const [isRecording, setIsRecording] = useState(false);
  const [elapsedTime, setElapsedTime] = useState(0);
  const [audioLevel, setAudioLevel] = useState(0); // 0 to 100%
  const [errorMessage, setErrorMessage] = useState(null);
  const [isStreamActive, setIsStreamActive] = useState(false);

  const canvasRef = useRef(null);
  const audioContextRef = useRef(null);
  const analyserRef = useRef(null);
  const streamRef = useRef(null);
  const recordedSamplesRef = useRef([]);
  const timerIntervalRef = useRef(null);
  const animFrameRef = useRef(null);

  // Initialize live audio monitor on mount or user click
  const startLiveMonitor = async () => {
    setErrorMessage(null);
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ 
        audio: {
          echoCancellation: false,
          noiseSuppression: false,
          autoGainControl: false,
        }
      });
      streamRef.current = stream;

      const AudioCtx = window.AudioContext || window.webkitAudioContext;
      const audioCtx = new AudioCtx();
      audioContextRef.current = audioCtx;

      const source = audioCtx.createMediaStreamSource(stream);
      const analyser = audioCtx.createAnalyser();
      analyser.fftSize = 1024;
      analyser.smoothingTimeConstant = 0.75;
      analyserRef.current = analyser;

      source.connect(analyser);
      setIsStreamActive(true);
      drawLiveVisualizer();
    } catch (err) {
      console.error('Microphone error:', err);
      setErrorMessage(
        err.name === 'NotAllowedError'
          ? 'Microphone access was denied. Please allow microphone permissions in your browser.'
          : 'Could not access acoustic input. Verify that your microphone or electronic stethoscope is plugged in.'
      );
    }
  };

  // Draw real-time acoustic waveform and frequency spectrum
  const drawLiveVisualizer = useCallback(() => {
    const canvas = canvasRef.current;
    const analyser = analyserRef.current;
    if (!canvas || !analyser) return;

    const ctx = canvas.getContext('2d');
    const width = canvas.width;
    const height = canvas.height;
    const bufferLength = analyser.frequencyBinCount;
    const timeData = new Uint8Array(bufferLength);
    const freqData = new Uint8Array(bufferLength);

    const render = () => {
      animFrameRef.current = requestAnimationFrame(render);
      analyser.getByteTimeDomainData(timeData);
      analyser.getByteFrequencyData(freqData);

      // Calculate instantaneous RMS volume level
      let sum = 0;
      for (let i = 0; i < bufferLength; i++) {
        const val = (timeData[i] - 128) / 128;
        sum += val * val;
      }
      const rms = Math.sqrt(sum / bufferLength);
      setAudioLevel(Math.min(100, Math.round(rms * 250)));

      // Clear Canvas
      ctx.clearRect(0, 0, width, height);

      // Background Grid / Auscultation Grid
      ctx.strokeStyle = 'rgba(113, 151, 138, 0.12)';
      ctx.lineWidth = 1;
      const gridSteps = 6;
      for (let i = 1; i < gridSteps; i++) {
        const y = (height / gridSteps) * i;
        ctx.beginPath();
        ctx.moveTo(0, y);
        ctx.lineTo(width, y);
        ctx.stroke();
      }

      // 1. Draw Frequency Spectrum Bars (Background fill)
      const numBars = 48;
      const barWidth = width / numBars;
      for (let i = 0; i < numBars; i++) {
        const barHeight = (freqData[i * 2] / 255) * (height * 0.75);
        ctx.fillStyle = 'rgba(36, 124, 120, 0.18)';
        ctx.fillRect(i * barWidth, height - barHeight, barWidth - 1, barHeight);
      }

      // 2. Draw Real-time Oscilloscope Waveform (Foreground line)
      ctx.lineWidth = 2.2;
      ctx.strokeStyle = '#247C78'; // Medical Teal
      ctx.beginPath();

      const sliceWidth = width / bufferLength;
      let x = 0;

      for (let i = 0; i < bufferLength; i++) {
        const v = timeData[i] / 128.0;
        const y = (v * height) / 2;

        if (i === 0) {
          ctx.moveTo(x, y);
        } else {
          ctx.lineTo(x, y);
        }
        x += sliceWidth;
      }

      ctx.lineTo(width, height / 2);
      ctx.stroke();
    };

    render();
  }, []);

  // Start recording auscultation audio
  const handleStartRecording = async () => {
    if (!isStreamActive) {
      await startLiveMonitor();
    }
    
    const audioCtx = audioContextRef.current;
    const stream = streamRef.current;
    if (!audioCtx || !stream) return;

    if (audioCtx.state === 'suspended') {
      await audioCtx.resume();
    }

    recordedSamplesRef.current = [];
    setElapsedTime(0);
    setIsRecording(true);
    setErrorMessage(null);

    // Use ScriptProcessorNode to capture raw Float32 audio samples
    const bufferSize = 4096;
    const processor = audioCtx.createScriptProcessor(bufferSize, 1, 1);
    const source = audioCtx.createMediaStreamSource(stream);

    processor.onaudioprocess = (e) => {
      const channel = e.inputBuffer.getChannelData(0);
      recordedSamplesRef.current.push(new Float32Array(channel));
    };

    source.connect(processor);
    processor.connect(audioCtx.destination);
    processor.port = processor; // retain reference

    // Countdown timer for standard clinical recording window
    const startTime = Date.now();
    timerIntervalRef.current = setInterval(() => {
      const currentElapsed = (Date.now() - startTime) / 1000;
      setElapsedTime(currentElapsed);

      if (currentElapsed >= RECORDING_DURATION_SECONDS) {
        handleStopRecording(processor, source, audioCtx.sampleRate);
      }
    }, 50);
  };

  // Stop recording and package into 16-bit PCM WAV File
  const handleStopRecording = useCallback((processor, source, nativeSampleRate) => {
    if (timerIntervalRef.current) {
      clearInterval(timerIntervalRef.current);
      timerIntervalRef.current = null;
    }

    setIsRecording(false);

    try {
      if (processor) {
        processor.disconnect();
        if (source) source.disconnect();
      }

      const chunks = recordedSamplesRef.current;
      if (!chunks || chunks.length === 0) return;

      // Flatten recorded chunks into a single Float32Array
      const totalSamples = chunks.reduce((acc, c) => acc + c.length, 0);
      const mergedSamples = new Float32Array(totalSamples);
      let offset = 0;
      for (const chunk of chunks) {
        mergedSamples.set(chunk, offset);
        offset += chunk.length;
      }

      // Resample to target 8,000 Hz if recorded at 44.1kHz or 48kHz
      const resampledSamples = resampleAudioBuffer(mergedSamples, nativeSampleRate || 48000, TARGET_SAMPLE_RATE);

      // Encode as standard 16-bit Mono PCM WAV
      const wavBlob = encodeWAV(resampledSamples, TARGET_SAMPLE_RATE);

      // Create a native File object
      const now = new Date();
      const timestamp = `${now.getFullYear()}${String(now.getMonth()+1).padStart(2,'0')}${String(now.getDate()).padStart(2,'0')}_${String(now.getHours()).padStart(2,'0')}${String(now.getMinutes()).padStart(2,'0')}${String(now.getSeconds()).padStart(2,'0')}`;
      const wavFile = new File([wavBlob], `auscultation_live_${timestamp}.wav`, { type: 'audio/wav' });

      if (onRecordingComplete) {
        onRecordingComplete(wavFile);
      }
    } catch (err) {
      console.error('Error packaging WAV file:', err);
      setErrorMessage('Failed to encode audio stream into standard PCM WAV.');
    }
  }, [onRecordingComplete]);

  // Cleanup on unmount
  useEffect(() => {
    return () => {
      if (timerIntervalRef.current) clearInterval(timerIntervalRef.current);
      if (animFrameRef.current) cancelAnimationFrame(animFrameRef.current);
      if (streamRef.current) {
        streamRef.current.getTracks().forEach(t => t.stop());
      }
      if (audioContextRef.current && audioContextRef.current.state !== 'closed') {
        audioContextRef.current.close();
      }
    };
  }, []);

  const progressPercent = Math.min(100, Math.round((elapsedTime / RECORDING_DURATION_SECONDS) * 100));

  return (
    <div className="live-auscultation-recorder-card">
      
      {/* Header with connection indicator */}
      <div className="recorder-top-row">
        <div className="recorder-status-badge">
          <span className={`signal-dot ${isStreamActive ? 'active' : ''}`} />
          <span className="signal-label">
            {isRecording 
              ? 'Recording Auscultation Sound...' 
              : isStreamActive 
                ? 'Stethoscope Input Connected' 
                : 'Acoustic Input Ready'}
          </span>
        </div>

        {/* Real-time decibel audio level indicator */}
        {isStreamActive && (
          <div className="audio-level-meter" title="Acoustic Signal Amplitude">
            <Volume2 size={14} className="level-icon" />
            <div className="level-bar-track">
              <div 
                className="level-bar-fill" 
                style={{ 
                  width: `${audioLevel}%`,
                  backgroundColor: audioLevel > 80 ? 'var(--accent-coral)' : 'var(--accent-primary)' 
                }} 
              />
            </div>
            <span className="level-text font-mono">{audioLevel}%</span>
          </div>
        )}
      </div>

      {/* Error Notice */}
      {errorMessage && (
        <div className="alert alert-error" style={{ marginBottom: '1rem' }}>
          <AlertCircle size={16} />
          <span>{errorMessage}</span>
        </div>
      )}

      {/* Real-time Oscilloscope & Spectrogram Canvas */}
      <div className="live-canvas-wrapper">
        <canvas 
          ref={canvasRef} 
          width={720} 
          height={160} 
          className="live-spectrogram-canvas" 
        />

        {!isStreamActive && (
          <div className="canvas-idle-overlay">
            <Radio size={36} className="text-teal" />
            <h4>Live Acoustic Stream Inactive</h4>
            <p>Click "Start Live Auscultation" below to activate your microphone or digital stethoscope.</p>
          </div>
        )}

        {isRecording && (
          <div className="recording-countdown-pill">
            <Timer size={14} className="spin" />
            <span className="font-mono">
              {elapsedTime.toFixed(1)}s / {RECORDING_DURATION_SECONDS}s
            </span>
          </div>
        )}
      </div>

      {/* Recording Progress Bar */}
      {isRecording && (
        <div className="recording-progress-track">
          <div className="recording-progress-fill" style={{ width: `${progressPercent}%` }} />
        </div>
      )}

      {/* Action Controls */}
      <div className="recorder-actions-row">
        {!isRecording ? (
          <button
            type="button"
            onClick={handleStartRecording}
            disabled={disabled}
            className="btn btn-primary btn-large signature-record-btn"
          >
            <Mic size={18} />
            <span>{isStreamActive ? 'Record 8.2s Auscultation' : 'Activate & Record Auscultation'}</span>
          </button>
        ) : (
          <button
            type="button"
            onClick={() => handleStopRecording(null, null, audioContextRef.current?.sampleRate)}
            className="btn btn-secondary btn-large stop-record-btn"
          >
            <Square size={16} fill="currentColor" />
            <span>Complete &amp; Process Sound</span>
          </button>
        )}

        <div className="recorder-guidance-text">
          <span>Standardizes at <strong>8,000 Hz 16-bit Mono PCM</strong> to conform to SPRSound trained models.</span>
        </div>
      </div>

    </div>
  );
}
