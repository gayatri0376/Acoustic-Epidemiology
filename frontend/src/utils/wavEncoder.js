/**
 * Client-Side 16-bit Mono PCM WAV Encoder
 * Converts raw Float32 audio buffers into a standard RIFF/WAVE PCM blob
 * compatible with SoundFile, Librosa, and Django binary header validation.
 */

export function encodeWAV(samples, sampleRate = 8000) {
  const buffer = new ArrayBuffer(44 + samples.length * 2);
  const view = new DataView(buffer);

  // Helper to write ASCII strings to DataView
  function writeString(offset, string) {
    for (let i = 0; i < string.length; i++) {
      view.setUint8(offset + i, string.charCodeAt(i));
    }
  }

  /* RIFF identifier */
  writeString(0, 'RIFF');
  /* file length minus 8 bytes */
  view.setUint32(4, 36 + samples.length * 2, true);
  /* RIFF type & format */
  writeString(8, 'WAVE');
  writeString(12, 'fmt ');
  /* format chunk length */
  view.setUint32(16, 16, true);
  /* sample format (1 = raw linear PCM) */
  view.setUint16(20, 1, true);
  /* channel count (1 = Mono) */
  view.setUint16(22, 1, true);
  /* sample rate (e.g. 8000 Hz) */
  view.setUint32(24, sampleRate, true);
  /* byte rate (sampleRate * numChannels * bitsPerSample / 8) */
  view.setUint32(28, sampleRate * 2, true);
  /* block align (numChannels * bitsPerSample / 8) */
  view.setUint16(32, 2, true);
  /* bits per sample (16 bit) */
  view.setUint16(34, 16, true);
  /* data chunk identifier */
  writeString(36, 'data');
  /* data chunk length */
  view.setUint32(40, samples.length * 2, true);

  // Float32 [-1.0, 1.0] -> 16-bit signed integer [-32768, 32767]
  let offset = 44;
  for (let i = 0; i < samples.length; i++, offset += 2) {
    const s = Math.max(-1, Math.min(1, samples[i]));
    const int16 = s < 0 ? s * 0x8000 : s * 0x7fff;
    view.setInt16(offset, int16, true);
  }

  return new Blob([view], { type: 'audio/wav' });
}

/**
 * Resamples an input Float32Array from inSampleRate to outSampleRate (e.g. 44.1kHz/48kHz -> 8kHz)
 */
export function resampleAudioBuffer(inBuffer, inSampleRate, outSampleRate = 8000) {
  if (inSampleRate === outSampleRate) return inBuffer;

  const ratio = inSampleRate / outSampleRate;
  const outLength = Math.round(inBuffer.length / ratio);
  const outBuffer = new Float32Array(outLength);

  for (let i = 0; i < outLength; i++) {
    const origIndex = i * ratio;
    const lower = Math.floor(origIndex);
    const upper = Math.min(lower + 1, inBuffer.length - 1);
    const frac = origIndex - lower;
    // Linear interpolation
    outBuffer[i] = (1 - frac) * inBuffer[lower] + frac * inBuffer[upper];
  }

  return outBuffer;
}
