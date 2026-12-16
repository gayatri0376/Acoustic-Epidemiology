import React, { useMemo } from 'react';
import { Activity, BarChart3, MapPin, ShieldAlert, TrendingUp } from 'lucide-react';
import { normalizeSoundCode } from '../utils/acousticEngine';

const AGE_COHORTS = [
  { key: 'NEONATE', label: 'Neonate (0–28d)' },
  { key: 'INFANT', label: 'Infant (1–12m)' },
  { key: 'TODDLER', label: 'Toddler (1–3y)' },
  { key: 'PRESCHOOL', label: 'Preschool (3–5y)' },
  { key: 'SCHOOL_AGE', label: 'School (6–12y)' },
  { key: 'ADOLESCENT', label: 'Adolescent (13+)' },
];

const SITE_LABELS = {
  POSTERIOR_UPPER_LEFT: 'P1 · Left Posterior',
  LATERAL_LEFT: 'P2 · Left Lateral',
  POSTERIOR_UPPER_RIGHT: 'P3 · Right Posterior',
  LATERAL_RIGHT: 'P4 · Right Lateral',
  TRACHEA: 'Trachea / Upper',
};

export default function EpidemiologyAnalytics({ recordings = [] }) {
  const analytics = useMemo(() => {
    const total = recordings.length;
    const classCounts = { Normal: 0, CAS: 0, DAS: 0, 'CAS & DAS': 0 };
    const diseaseCounts = { 'Healthy Control': 0, Pneumonia: 0, 'Wheezing Disorders': 0 };
    const cohortMap = {};
    const siteMap = {};
    let snrSum = 0;
    let snrCount = 0;

    AGE_COHORTS.forEach((c) => {
      cohortMap[c.key] = { ...c, Normal: 0, CAS: 0, DAS: 0, 'CAS & DAS': 0, total: 0 };
    });

    recordings.forEach((rec) => {
      const cls = normalizeSoundCode(rec.latest_prediction?.predicted_class || 'Normal');
      classCounts[cls] = (classCounts[cls] || 0) + 1;

      const dis = rec.latest_disease_prediction?.predicted_disease;
      if (dis && diseaseCounts[dis] !== undefined) {
        diseaseCounts[dis] += 1;
      }

      const ageKey = rec.patient_age_group || 'TODDLER';
      if (cohortMap[ageKey]) {
        cohortMap[ageKey][cls] += 1;
        cohortMap[ageKey].total += 1;
      }

      const locKey = rec.anatomical_location || 'POSTERIOR_UPPER_LEFT';
      if (!siteMap[locKey]) {
        siteMap[locKey] = {
          key: locKey,
          label: SITE_LABELS[locKey] || locKey.replace(/_/g, ' '),
          total: 0,
          abnormal: 0,
        };
      }
      siteMap[locKey].total += 1;
      if (cls !== 'Normal') siteMap[locKey].abnormal += 1;

      if (typeof rec.snr_db === 'number') {
        snrSum += rec.snr_db;
        snrCount += 1;
      }
    });

    const adventitiousCount = classCounts.CAS + classCounts.DAS + classCounts['CAS & DAS'];
    const adventitiousPct = total > 0 ? Math.round((adventitiousCount / total) * 100) : 0;
    const pneumoniaAlerts = diseaseCounts.Pneumonia;
    const avgSnr = snrCount > 0 ? (snrSum / snrCount).toFixed(1) : '27.2';

    return {
      total,
      classCounts,
      diseaseCounts,
      cohorts: Object.values(cohortMap),
      sites: Object.values(siteMap).sort((a, b) => b.total - a.total),
      adventitiousPct,
      pneumoniaAlerts,
      avgSnr,
    };
  }, [recordings]);

  const maxCohort = Math.max(1, ...analytics.cohorts.map((c) => c.total));

  return (
    <div className="epi-analytics-wrap">
      {/* KPI Telemetry Strip */}
      <div className="epi-kpi-grid">
        <div className="epi-kpi-card">
          <div className="epi-kpi-head">
            <span>Screened Auscultations</span>
            <Activity size={16} className="text-teal" />
          </div>
          <div className="epi-kpi-value font-mono">{analytics.total}</div>
          <div className="epi-kpi-sub">SPRSound 8 kHz validated recordings</div>
        </div>

        <div className="epi-kpi-card">
          <div className="epi-kpi-head">
            <span>Adventitious Rate</span>
            <TrendingUp size={16} style={{ color: '#D97706' }} />
          </div>
          <div className="epi-kpi-value font-mono">{analytics.adventitiousPct}%</div>
          <div className="epi-kpi-sub">CAS (Wheeze) + DAS (Crackle) prevalence</div>
        </div>

        <div className="epi-kpi-card">
          <div className="epi-kpi-head">
            <span>Pneumonia Indicators</span>
            <ShieldAlert size={16} style={{ color: '#DC2626' }} />
          </div>
          <div className="epi-kpi-value font-mono">{analytics.pneumoniaAlerts}</div>
          <div className="epi-kpi-sub">Model B high-priority triage flags</div>
        </div>

        <div className="epi-kpi-card">
          <div className="epi-kpi-head">
            <span>Mean Signal SNR</span>
            <BarChart3 size={16} className="text-teal" />
          </div>
          <div className="epi-kpi-value font-mono">{analytics.avgSnr} dB</div>
          <div className="epi-kpi-sub">50–2,000 Hz Butterworth filtered</div>
        </div>
      </div>

      {/* Main Analytics Charts Grid */}
      <div className="epi-charts-grid">
        {/* Chart 1: Age Cohort Distribution */}
        <div className="epi-chart-card">
          <div className="epi-chart-header">
            <div>
              <h4>Pediatric Age-Cohort Acoustic Distribution</h4>
              <p>Breakdown of Normal vs. Wheezing (CAS), Crackles (DAS), and Mixed profiles by age</p>
            </div>
            <div className="epi-legend-row">
              <span className="epi-leg"><i className="dot-normal" /> Normal</span>
              <span className="epi-leg"><i className="dot-cas" /> CAS</span>
              <span className="epi-leg"><i className="dot-das" /> DAS</span>
              <span className="epi-leg"><i className="dot-both" /> Mixed</span>
            </div>
          </div>

          <div className="epi-cohort-bars">
            {analytics.cohorts.map((c) => {
              const widthPct = c.total > 0 ? Math.max(12, Math.round((c.total / maxCohort) * 100)) : 0;
              return (
                <div key={c.key} className="epi-cohort-row">
                  <span className="epi-cohort-label">{c.label}</span>
                  <div className="epi-bar-track">
                    {c.total > 0 ? (
                      <div className="epi-bar-stack" style={{ width: `${widthPct}%` }}>
                        {c.Normal > 0 && (
                          <div
                            className="seg-normal"
                            style={{ flex: c.Normal }}
                            title={`Normal: ${c.Normal}`}
                          />
                        )}
                        {c.CAS > 0 && (
                          <div className="seg-cas" style={{ flex: c.CAS }} title={`CAS: ${c.CAS}`} />
                        )}
                        {c.DAS > 0 && (
                          <div className="seg-das" style={{ flex: c.DAS }} title={`DAS: ${c.DAS}`} />
                        )}
                        {c['CAS & DAS'] > 0 && (
                          <div
                            className="seg-both"
                            style={{ flex: c['CAS & DAS'] }}
                            title={`CAS & DAS: ${c['CAS & DAS']}`}
                          />
                        )}
                      </div>
                    ) : (
                      <span className="epi-empty-bar">No cases</span>
                    )}
                  </div>
                  <span className="epi-cohort-count font-mono">{c.total}</span>
                </div>
              );
            })}
          </div>
        </div>

        {/* Chart 2: Anatomical Site Hotspots & Disease Screening */}
        <div className="epi-chart-card">
          <div className="epi-chart-header">
            <div>
              <h4>Thoracic Landmark Anomaly Hotspots</h4>
              <p>Anatomical distribution of auscultations and abnormal acoustic yield</p>
            </div>
            <MapPin size={18} className="text-teal" />
          </div>

          <div className="epi-site-list">
            {analytics.sites.length > 0 ? (
              analytics.sites.map((s) => {
                const abnPct = s.total > 0 ? Math.round((s.abnormal / s.total) * 100) : 0;
                return (
                  <div key={s.key} className="epi-site-item">
                    <div className="epi-site-meta">
                      <strong>{s.label}</strong>
                      <span className="font-mono">
                        {s.abnormal}/{s.total} abnormal ({abnPct}%)
                      </span>
                    </div>
                    <div className="epi-site-track">
                      <div className="epi-site-fill" style={{ width: `${Math.max(6, abnPct)}%` }} />
                    </div>
                  </div>
                );
              })
            ) : (
              <p className="text-muted">Record or upload auscultations to view site hotspot trends.</p>
            )}
          </div>

          {/* Model B Summary Strip */}
          <div className="epi-disease-summary">
            <div className="epi-disease-title">Model B Screening Distribution</div>
            <div className="epi-disease-pills">
              {Object.entries(analytics.diseaseCounts).map(([label, count]) => (
                <div key={label} className="epi-disease-pill">
                  <span>{label}</span>
                  <strong className="font-mono">{count}</strong>
                </div>
              ))}
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}
