import React, { useEffect, useRef, useState } from 'react';
import { BookOpen, Pause, Volume2 } from 'lucide-react';
import { TARGET_CATEGORIES } from '../utils/clinicalCategories';
import { createSampleAudioFile } from '../utils/acousticEngine';

export default function ClinicalCategoriesReference() {
  const [playingCat, setPlayingCat] = useState(null);
  const audioRef = useRef(null);
  const urlRef = useRef(null);

  const stopAudio = () => {
    if (audioRef.current) {
      audioRef.current.pause();
      audioRef.current = null;
    }
    if (urlRef.current) {
      URL.revokeObjectURL(urlRef.current);
      urlRef.current = null;
    }
    setPlayingCat(null);
  };

  useEffect(() => () => stopAudio(), []);

  const handleTogglePlay = async (catCode) => {
    if (playingCat === catCode) {
      stopAudio();
      return;
    }
    stopAudio();
    try {
      setPlayingCat(catCode);
      const { file } = await createSampleAudioFile(catCode, 3.6);
      const url = URL.createObjectURL(file);
      urlRef.current = url;
      const audio = new Audio(url);
      audioRef.current = audio;
      audio.addEventListener('ended', stopAudio);
      await audio.play();
    } catch {
      stopAudio();
    }
  };

  return (
    <section id="categories-section" className="atlas-section">
      <div className="section-title-wrap">
        <div className="section-badge">
          <BookOpen size={14} /> SPRSound Acoustic Atlas
        </div>
        <h2>Target Pediatric Respiratory Categories</h2>
        <p className="section-sub">
          Four evaluated pediatric auscultation classes. Click any category card to audition its synthesized acoustic profile.
        </p>
      </div>

      <div className="atlas-categories-grid">
        {Object.values(TARGET_CATEGORIES).map((cat) => {
          const isPlaying = playingCat === cat.code;
          const slug = cat.code.toLowerCase().replace(/[^a-z0-9]/g, '-');
          return (
            <div
              key={cat.code}
              className={`atlas-category-card ${isPlaying ? 'playing' : ''}`}
              id={`cat-card-${slug}`}
            >
              <div className="atlas-card-top">
                <span className={`atlas-code-pill cat-${slug}`}>{cat.code}</span>
                <span className="atlas-sound-type font-mono">{cat.soundType}</span>
              </div>

              <h3 className="atlas-card-title">{cat.label}</h3>
              <p className="atlas-card-short">{cat.shortDescription}</p>

              <div className="atlas-specs-box">
                <div className="atlas-spec-row">
                  <span>Acoustic Duration</span>
                  <strong className="font-mono">{cat.duration}</strong>
                </div>
                <div className="atlas-spec-row">
                  <span>Frequency Spectrum</span>
                  <strong className="font-mono">{cat.frequencyRange}</strong>
                </div>
              </div>

              <p className="atlas-card-clinical">{cat.clinicalSummary}</p>

              <button
                type="button"
                onClick={() => handleTogglePlay(cat.code)}
                className={`btn btn-sm ${isPlaying ? 'btn-primary' : 'btn-secondary'} atlas-play-btn`}
              >
                {isPlaying ? (
                  <>
                    <Pause size={14} /> Stop Sample Audio
                  </>
                ) : (
                  <>
                    <Volume2 size={14} /> Audition {cat.code} Sound
                  </>
                )}
              </button>
            </div>
          );
        })}
      </div>
    </section>
  );
}
