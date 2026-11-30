import React, { useState, useMemo } from 'react';
import { 
  Stethoscope, 
  Activity, 
  Info, 
  CheckCircle2, 
  AlertTriangle,
  ChevronRight,
  ShieldAlert
} from 'lucide-react';

// Anatomical landmarks definition for pediatric pulmonary auscultation
const THORACIC_SITES = {
  // Posterior Points (SPRSound Standard Protocol p1, p2, p3, p4)
  posterior: [
    {
      id: 'POSTERIOR_UPPER_LEFT',
      code: 'P1',
      label: 'Left Posterior Lung Field',
      desc: 'Left posterior interscapular region',
      x: 35, // percentage on SVG
      y: 38,
    },
    {
      id: 'LATERAL_LEFT',
      code: 'P2',
      label: 'Left Lateral Chest Wall',
      desc: 'Left mid-axillary 5th intercostal space',
      x: 18,
      y: 60,
    },
    {
      id: 'POSTERIOR_UPPER_RIGHT',
      code: 'P3',
      label: 'Right Posterior Lung Field',
      desc: 'Right posterior interscapular region',
      x: 65,
      y: 38,
    },
    {
      id: 'LATERAL_RIGHT',
      code: 'P4',
      label: 'Right Lateral Chest Wall',
      desc: 'Right mid-axillary 5th intercostal space',
      x: 82,
      y: 60,
    },
  ],

  // Anterior Points
  anterior: [
    {
      id: 'TRACHEA',
      code: 'TR',
      label: 'Trachea / Suprasternal',
      desc: 'Upper airway central airflow',
      x: 50,
      y: 20,
    },
    {
      id: 'ANTERIOR_UPPER_RIGHT',
      code: 'A_UR',
      label: 'Right Anterior Apex',
      desc: 'Right infraclavicular 2nd intercostal',
      x: 32,
      y: 36,
    },
    {
      id: 'ANTERIOR_UPPER_LEFT',
      code: 'A_UL',
      label: 'Left Anterior Apex',
      desc: 'Left infraclavicular 2nd intercostal',
      x: 68,
      y: 36,
    },
    {
      id: 'ANTERIOR_LOWER_RIGHT',
      code: 'A_LR',
      label: 'Right Anterior Base',
      desc: 'Right anterior 5th intercostal space',
      x: 30,
      y: 65,
    },
    {
      id: 'ANTERIOR_LOWER_LEFT',
      code: 'A_LL',
      label: 'Left Anterior Base',
      desc: 'Left anterior 5th intercostal space',
      x: 70,
      y: 65,
    },
  ]
};

export default function ThoracicAuscultationMap({ 
  recordings = [], 
  selectedSite, 
  onSelectSite 
}) {
  const [viewMode, setViewMode] = useState('posterior'); // 'posterior' | 'anterior'

  // Map each anatomical site to its latest recording and prediction result
  const siteAnalysisMap = useMemo(() => {
    const map = {};
    for (const rec of recordings) {
      const loc = rec.anatomical_location;
      if (!loc) continue;

      // Normalize p1..p4 aliases to standard enum keys if present
      let key = loc;
      if (loc.toLowerCase() === 'p1' || loc.toLowerCase() === 'p_1') key = 'POSTERIOR_UPPER_LEFT';
      if (loc.toLowerCase() === 'p2' || loc.toLowerCase() === 'p_2') key = 'LATERAL_LEFT';
      if (loc.toLowerCase() === 'p3' || loc.toLowerCase() === 'p_3') key = 'POSTERIOR_UPPER_RIGHT';
      if (loc.toLowerCase() === 'p4' || loc.toLowerCase() === 'p_4') key = 'LATERAL_RIGHT';

      if (!map[key] || new Date(rec.created_at) > new Date(map[key].created_at)) {
        map[key] = {
          recording: rec,
          prediction: rec.latest_prediction?.predicted_class || null,
          hasAdventitious: rec.latest_prediction?.predicted_class && rec.latest_prediction.predicted_class !== 'Normal'
        };
      }
    }
    return map;
  }, [recordings]);

  const currentLandmarks = THORACIC_SITES[viewMode];

  // Calculate overall thoracic pulmonary sound distribution
  const summary = useMemo(() => {
    let normalCount = 0;
    let wheezeCount = 0;
    let crackleCount = 0;
    let mixedCount = 0;
    let examinedCount = 0;

    Object.values(siteAnalysisMap).forEach(item => {
      examinedCount++;
      if (item.prediction === 'Normal') normalCount++;
      else if (item.prediction === 'CAS') wheezeCount++;
      else if (item.prediction === 'DAS') crackleCount++;
      else if (item.prediction === 'CAS & DAS') mixedCount++;
    });

    return {
      examinedCount,
      normalCount,
      wheezeCount,
      crackleCount,
      mixedCount,
      hasAsymmetry: (wheezeCount > 0 || crackleCount > 0 || mixedCount > 0)
    };
  }, [siteAnalysisMap]);

  return (
    <div className="thoracic-auscultation-map-card">
      
      {/* Top Header & View Mode Switcher */}
      <div className="map-header-row">
        <div>
          <div className="map-badge">
            <Stethoscope size={14} /> Multi-Site Pulmonary Spatial Mapping
          </div>
          <h3 className="map-title">Pediatric Thoracic Auscultation Heatmap</h3>
          <p className="map-sub">
            Spatial distribution of respiratory breath sounds across standardized chest examination sites.
          </p>
        </div>

        {/* View Toggle */}
        <div className="view-toggle-pills" role="radiogroup" aria-label="Select thoracic view">
          <button
            type="button"
            onClick={() => setViewMode('posterior')}
            className={`view-pill ${viewMode === 'posterior' ? 'active' : ''}`}
          >
            Posterior (Back &bull; SPRSound p1-p4)
          </button>
          <button
            type="button"
            onClick={() => setViewMode('anterior')}
            className={`view-pill ${viewMode === 'anterior' ? 'active' : ''}`}
          >
            Anterior (Chest &bull; Front)
          </button>
        </div>
      </div>

      <div className="map-body-grid">
        
        {/* LEFT: Anatomical Vector Silhouette with Interactive Hotspots */}
        <div className="map-canvas-container">
          
          <svg 
            viewBox="0 0 400 360" 
            className="thoracic-svg-silhouette" 
            aria-label={`Pediatric thoracic diagram ${viewMode} view`}
          >
            <defs>
              <linearGradient id="lungGradient" x1="0%" y1="0%" x2="0%" y2="100%">
                <stop offset="0%" stopColor="#E5EFE9" stopOpacity="0.8" />
                <stop offset="100%" stopColor="#D5E6DF" stopOpacity="0.95" />
              </linearGradient>
            </defs>

            {/* Torso Outline */}
            <path 
              d="M140 30 Q 200 45 260 30 Q 320 60 330 110 Q 315 200 310 320 L 90 320 Q 85 200 70 110 Q 80 60 140 30 Z" 
              fill="#F8FAF7" 
              stroke="#CBD7D0" 
              strokeWidth="2" 
            />

            {/* Left Lung Silhouette */}
            <path 
              d="M120 70 C 135 60 175 75 180 110 C 185 160 180 250 140 260 C 110 260 100 180 105 120 Z" 
              fill="url(#lungGradient)" 
              stroke="#A8C4B8" 
              strokeWidth="1.5" 
            />

            {/* Right Lung Silhouette */}
            <path 
              d="M280 70 C 265 60 225 75 220 110 C 215 160 220 250 260 260 C 290 260 300 180 295 120 Z" 
              fill="url(#lungGradient)" 
              stroke="#A8C4B8" 
              strokeWidth="1.5" 
            />

            {/* Rib & Spine Guide Marks */}
            <path d="M200 50 L 200 290" stroke="#CBD7D0" strokeWidth="1.5" strokeDasharray="3 3" />
            <path d="M120 130 Q 200 150 280 130" stroke="#CBD7D0" strokeWidth="1" strokeDasharray="2 3" opacity="0.6" />
            <path d="M115 190 Q 200 210 285 190" stroke="#CBD7D0" strokeWidth="1" strokeDasharray="2 3" opacity="0.6" />

            {/* View Watermark */}
            <text x="200" y="305" textAnchor="middle" fill="#829690" fontSize="11" fontWeight="600" letterSpacing="0.05em">
              {viewMode.toUpperCase()} VIEW
            </text>
          </svg>

          {/* Interactive Auscultation Hotspot Nodes */}
          {currentLandmarks.map((point) => {
            const data = siteAnalysisMap[point.id];
            const isSelected = selectedSite === point.id;
            const pred = data?.prediction;

            // Determine status style
            let statusClass = 'unexamined';
            if (pred === 'Normal') statusClass = 'normal';
            else if (pred === 'CAS') statusClass = 'wheeze';
            else if (pred === 'DAS') statusClass = 'crackle';
            else if (pred === 'CAS & DAS') statusClass = 'mixed';

            return (
              <button
                key={point.id}
                type="button"
                onClick={() => onSelectSite && onSelectSite(point.id)}
                className={`auscultation-hotspot ${statusClass} ${isSelected ? 'selected' : ''}`}
                style={{ left: `${point.x}%`, top: `${point.y}%` }}
                title={`${point.code}: ${point.label} (${pred || 'Unexamined'})`}
                aria-label={`${point.label}, status: ${pred || 'unexamined'}`}
              >
                <span className="hotspot-code">{point.code}</span>
                {isSelected && <span className="hotspot-pulse-ring" />}
              </button>
            );
          })}

        </div>

        {/* RIGHT: Auscultation Sites Legend & Regional Summary */}
        <div className="map-legend-col">
          
          <div className="legend-status-card">
            <h4 className="legend-heading">Acoustic Status Legend</h4>
            <div className="legend-items-list">
              <div className="legend-row">
                <span className="status-dot dot-normal" />
                <span className="legend-name">Normal (Clear Vesicular)</span>
                <span className="legend-count font-mono">{summary.normalCount}</span>
              </div>
              <div className="legend-row">
                <span className="status-dot dot-wheeze" />
                <span className="legend-name">Continuous (Wheezes / CAS)</span>
                <span className="legend-count font-mono">{summary.wheezeCount}</span>
              </div>
              <div className="legend-row">
                <span className="status-dot dot-crackle" />
                <span className="legend-name">Discontinuous (Crackles / DAS)</span>
                <span className="legend-count font-mono">{summary.crackleCount}</span>
              </div>
              <div className="legend-row">
                <span className="status-dot dot-mixed" />
                <span className="legend-name">Mixed (CAS &amp; DAS)</span>
                <span className="legend-count font-mono">{summary.mixedCount}</span>
              </div>
            </div>
          </div>

          {/* Regional Auscultation Summary */}
          <div className="regional-summary-card">
            <div className="summary-title-row">
              <Activity size={16} className="text-teal" />
              <h4>Pulmonary Acoustic Profile</h4>
            </div>
            
            <p className="summary-text">
              {summary.examinedCount === 0 ? (
                'No thoracic sites analyzed for this patient yet. Select a location to record or inspect audio.'
              ) : summary.hasAsymmetry ? (
                `Acoustic anomalies detected across examined regions. ${
                  summary.crackleCount > 0 ? `Localized crackles observed (${summary.crackleCount} site${summary.crackleCount > 1 ? 's' : ''}). ` : ''
                }${
                  summary.wheezeCount > 0 ? `Continuous wheezes identified (${summary.wheezeCount} site${summary.wheezeCount > 1 ? 's' : ''}).` : ''
                }`
              ) : (
                `All ${summary.examinedCount} evaluated thoracic locations exhibit bilateral normal vesicular breath sounds.`
              )}
            </p>

            <div className="summary-footer-tip">
              <Info size={13} />
              <span>Click any hotspot above to filter recordings or set target auscultation site.</span>
            </div>
          </div>

        </div>

      </div>

    </div>
  );
}
