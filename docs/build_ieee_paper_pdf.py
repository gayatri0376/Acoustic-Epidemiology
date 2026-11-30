#!/usr/bin/env python3
"""
Acoustic Epidemiology: IEEE Conference Paper HTML & PDF Compiler
Generates publication-quality IEEE two-column paper with embedded diagrams.
"""

import base64
from pathlib import Path
import subprocess

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DOCS_DIR = PROJECT_ROOT / "docs"
FIG_DIR = DOCS_DIR / "research_figures"
HTML_OUT = DOCS_DIR / "IEEE_RESEARCH_PAPER.html"
PDF_OUT = DOCS_DIR / "IEEE_RESEARCH_PAPER_PUBLICATION.pdf"

def img_b64(filename):
    p = FIG_DIR / filename
    if not p.exists():
        return ""
    data = base64.b64encode(p.read_bytes()).decode("utf-8")
    return f"data:image/png;base64,{data}"

def build_html():
    fig1 = img_b64("fig1_system_architecture.png")
    fig2 = img_b64("fig2_preprocessing_pipeline.png")
    fig3 = img_b64("fig3_cnn_architecture.png")
    fig4 = img_b64("fig4_patient_partitioning.png")
    fig5 = img_b64("fig5_confusion_matrices.png")
    fig7 = img_b64("fig7_performance_comparison.png")

    html_content = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Acoustic Epidemiology: Patient-Independent Classification of Pediatric Respiratory Sounds</title>
<style>
  @page {{
    size: letter;
    margin: 0.75in 0.65in 0.75in 0.65in;
  }}

  * {{
    box-sizing: border-box;
  }}

  body {{
    font-family: "Times New Roman", Times, "Nimbus Roman No9 L", serif;
    font-size: 9.5pt;
    line-height: 1.25;
    color: #000;
    margin: 0;
    padding: 0;
    background: #fff;
  }}

  /* Title & Header Section (Span Full Width) */
  .paper-header {{
    text-align: center;
    margin-bottom: 14pt;
  }}

  .paper-title {{
    font-size: 20pt;
    font-weight: bold;
    line-height: 1.18;
    margin: 0 0 10pt 0;
    letter-spacing: -0.01em;
  }}

  .authors-block {{
    display: flex;
    justify-content: center;
    gap: 24pt;
    flex-wrap: wrap;
    margin-bottom: 8pt;
  }}

  .author-col {{
    font-size: 9pt;
    line-height: 1.25;
    max-width: 140pt;
  }}

  .author-name {{
    font-size: 10pt;
    font-weight: bold;
    display: block;
    margin-bottom: 2pt;
  }}

  .author-dept {{
    font-size: 8pt;
    font-style: italic;
    color: #222;
    display: block;
  }}

  .author-email {{
    font-family: "Courier New", Courier, monospace;
    font-size: 7.5pt;
    color: #333;
    display: block;
    margin-top: 2pt;
  }}

  .affil-banner {{
    font-size: 8.5pt;
    font-style: italic;
    color: #333;
    margin-top: 4pt;
  }}

  /* Abstract & Keywords (Spanning or Top of Columns) */
  .abstract-box {{
    margin: 0 16pt 14pt 16pt;
    text-align: justify;
    font-size: 8.8pt;
    line-height: 1.28;
  }}

  .abstract-label {{
    font-weight: bold;
    font-style: italic;
  }}

  .keywords-block {{
    margin-top: 4pt;
    font-size: 8.8pt;
  }}

  .keywords-label {{
    font-weight: bold;
    font-style: italic;
  }}

  /* Two-Column Layout */
  .two-column {{
    column-count: 2;
    column-gap: 0.24in;
    text-align: justify;
  }}

  /* Section Headings */
  h2.sec-heading {{
    font-size: 9.5pt;
    font-weight: bold;
    font-variant: small-caps;
    text-align: center;
    margin: 12pt 0 5pt 0;
    letter-spacing: 0.05em;
    break-after: avoid;
  }}

  h3.subsec-heading {{
    font-size: 9pt;
    font-weight: bold;
    font-style: italic;
    margin: 8pt 0 3pt 0;
    break-after: avoid;
  }}

  p {{
    margin: 0 0 5pt 0;
    text-indent: 1em;
  }}

  p.no-indent {{
    text-indent: 0;
  }}

  /* Figures */
  .figure-wrap {{
    margin: 8pt 0;
    text-align: center;
    break-inside: avoid;
  }}

  .figure-wrap img {{
    max-width: 100%;
    height: auto;
    border: 1px solid #ddd;
    border-radius: 2px;
  }}

  .full-width-fig {{
    column-span: all;
    margin: 10pt 0;
    text-align: center;
    break-inside: avoid;
  }}

  .full-width-fig img {{
    max-width: 98%;
    height: auto;
    border: 1px solid #ccc;
  }}

  .fig-caption {{
    font-size: 8pt;
    line-height: 1.2;
    text-align: justify;
    margin-top: 4pt;
    color: #111;
  }}

  .fig-caption strong {{
    font-weight: bold;
  }}

  /* Formal IEEE Tables */
  .table-wrap {{
    margin: 9pt 0;
    text-align: center;
    break-inside: avoid;
  }}

  .table-title {{
    font-size: 8pt;
    font-weight: bold;
    font-variant: small-caps;
    margin-bottom: 3pt;
    letter-spacing: 0.04em;
  }}

  table.ieee-table {{
    width: 100%;
    border-collapse: collapse;
    font-size: 7.5pt;
    line-height: 1.18;
    margin: 0 auto;
  }}

  table.ieee-table th, table.ieee-table td {{
    padding: 3pt 3pt;
    text-align: center;
  }}

  table.ieee-table th {{
    font-weight: bold;
    border-top: 1.2pt solid #000;
    border-bottom: 0.8pt solid #000;
    background-color: #fafafa;
  }}

  table.ieee-table td {{
    border-bottom: 0.4pt solid #e0e0e0;
  }}

  table.ieee-table tr:last-child td {{
    border-bottom: 1.2pt solid #000;
  }}

  table.ieee-table td.left-align {{
    text-align: left;
  }}

  /* Math Equations */
  .equation {{
    display: flex;
    justify-content: space-between;
    align-items: center;
    margin: 5pt 0;
    padding: 0 4pt;
    font-family: "Times New Roman", Times, serif;
    font-style: italic;
    font-size: 9pt;
  }}

  .eq-num {{
    font-style: normal;
  }}

  /* References */
  .references-sec {{
    font-size: 7.8pt;
    line-height: 1.22;
  }}

  .ref-item {{
    margin-bottom: 3pt;
    text-indent: -1.2em;
    padding-left: 1.2em;
  }}
</style>
</head>
<body>

  <!-- Full Width Header -->
  <div class="paper-header">
    <div class="paper-title">
      Acoustic Epidemiology: Patient-Independent Classification of Pediatric Respiratory Sounds Using Dual-Pooling CNNs and Multi-Scale Temporal Scanning
    </div>

    <div class="authors-block">
      <div class="author-col">
        <span class="author-name">Gayatri</span>
        <span class="author-dept">Lead System Architect &amp; Software Systems Engineering</span>
      </div>
      <div class="author-col">
        <span class="author-name">Mohini</span>
        <span class="author-dept">Lead Neural Computing &amp; Machine Learning Modeling</span>
      </div>
      <div class="author-col">
        <span class="author-name">Samruddhi</span>
        <span class="author-dept">Lead Signal Processing &amp; Data Pipeline Engineering</span>
      </div>
      <div class="author-col">
        <span class="author-name">Shreya</span>
        <span class="author-dept">Lead Human-Computer Interaction &amp; Clinical Visualization</span>
      </div>
      <div class="author-col">
        <span class="author-name">Vishal</span>
        <span class="author-dept">Lead QA, Verification &amp; Clinical Protocols</span>
      </div>
    </div>

    <div class="affil-banner">
      Acoustic Epidemiology Collaborative Research Group &bull; Shanghai Children's Medical Center Dataset Study
    </div>
  </div>

  <!-- Abstract & Keywords -->
  <div class="abstract-box">
    <span class="abstract-label">Abstract&mdash;</span>Pediatric respiratory infections are among the leading causes of acute morbidity and hospitalization in young children globally. Although computerized respiratory sound analysis offers an objective pathway for automated pulmonary triage, existing machine learning literature suffers from three pervasive vulnerabilities: patient-level data leakage, reliance on adult datasets that fail to reflect pediatric thoracic acoustics, and the direct prediction of systemic hospital discharge diagnoses from localized chest auscultations. 
    In this study, we present <strong>Acoustic Epidemiology</strong>, an open, reproducible, patient-disjoint deep-learning framework for four-class pediatric respiratory sound classification evaluated on the SJTU Paediatric Respiratory Sound Database (SPRSound). We first investigate the diagnostic granularity dilemma, demonstrating that predicting systemic disease categories (<em>Healthy Control</em>, <em>Pneumonia</em>, <em>Wheezing Disorders</em>) from single-channel stethoscopy leads to catastrophic model collapse (yielding 0.00% recall on wheezing disorders) because over 70% of thoracic recordings from diseased pediatric patients contain acoustically normal vesicular breath sounds. 
    Reframing the task around acoustic sound categories (<em>Normal</em>, <em>Continuous Adventitious Sounds [CAS / Wheezes]</em>, <em>Discontinuous Adventitious Sounds [DAS / Crackles]</em>, and <em>CAS &amp; DAS</em>), we design a 4-block 2D Convolutional Neural Network (CNN) featuring a concatenated <strong>Dual-Pooling</strong> layer (Global Average Pooling and Global Max Pooling) and targeted time-frequency augmentation. On an independent held-out benchmark of 347 recordings from 41 unseen patients (strictly zero patient overlap), our baseline model achieves <strong>58.50% Accuracy</strong>, <strong>37.12% Balanced Accuracy</strong>, and a <strong>0.3018 Macro F1-Score</strong>, actively identifying all four classes with per-class recalls of 77.59% (<em>Normal</em>), 45.83% (<em>DAS</em>), 23.53% (<em>CAS &amp; DAS</em>), and 1.54% (<em>CAS</em>). 
    To overcome temporal truncation caused by fixed 8.192-second center-cropping, we develop a multi-scale sliding-window scanning protocol evaluated across complete uncropped audio files. Using an abnormality-weighted maximum aggregation strategy pre-registered on validation data, sliding-window scanning increases crackle (<em>DAS</em>) recall from 45.83% to <strong>50.00%</strong> (stride 64) and <strong>54.17%</strong> (stride 32). However, wheeze (<em>CAS</em>) recall remains at 0.00%, illustrating that test-time temporal scanning can recover localized transient anomalies but cannot compensate for representation deficits caused by severe training class imbalance (10.3:1) and weak recording-level labels. We provide our models, preprocessing pipeline, and clinical web workstation as an open baseline, explicitly concluding that current acoustic models serve as decision-support aids rather than standalone diagnostic tools.
    <div class="keywords-block">
      <span class="keywords-label">Keywords&mdash;</span>Pediatric auscultation, respiratory sound classification, SPRSound, convolutional neural networks, dual pooling, sliding-window inference, data leakage, Grad-CAM interpretability.
    </div>
  </div>

  <!-- Two-Column Main Content -->
  <div class="two-column">

    <h2 class="sec-heading">I. Introduction</h2>
    <p>Acute respiratory tract infections—including pneumonia, bronchiolitis, and reactive airway diseases—account for over 700,000 deaths annually among children under five years of age, predominantly in low- and middle-income regions [1]. In pediatric practice, physical examination of the chest via auscultation remains the initial frontline screening tool. Clinicians listen for adventitious acoustic phenomena superimposed on baseline vesicular breathing: continuous, musical wheezes (indicative of small-airway constriction) and discontinuous, explosive crackles (indicative of alveolar fluid accumulation or reopening of atelectatic lung units) [2].</p>
    
    <p>Despite its ubiquity, conventional acoustic stethoscopy is hindered by inherent subjectivity, low inter-examiner agreement (often with Cohen's kappa &kappa; &lt; 0.40 even among trained pediatricians), and ambient acoustic contamination in busy emergency wards [3]. These shortcomings have motivated the development of computerized respiratory sound analysis (CRSA) algorithms that ingest digitized stethoscopic audio and generate automated classifications [4].</p>

    <p>However, translating machine learning algorithms from proof-of-concept demonstrations to credible clinical tools has encountered substantial methodological roadblocks. A critical review of published biomedical sound literature reveals widespread vulnerabilities:</p>

    <p><em>1) Patient-Level Data Leakage:</em> Many published studies divide audio into training, validation, and test sets through random sample-level or segment-level shuffling [5]. When multiple auscultation recordings from the same child appear in both training and test partitions, networks learn the patient's unique anatomical acoustic transfer function, sensor placement resonance, and background hospital room noise rather than generalized pathology. Such models frequently report inflated classification accuracies exceeding 90%, only to collapse when tested on genuinely unseen patients.</p>

    <p><em>2) The Adult-Pediatric Disparity:</em> Most available open benchmarks, such as the ICBHI 2017 challenge dataset [6], are predominantly composed of elderly adult patients diagnosed with chronic obstructive pulmonary disease (COPD). Pediatric chests possess fundamentally distinct acoustic properties: higher baseline respiratory rates (often 30–60 breaths per minute in infants compared to 12–20 bpm in adults), significantly narrower airway calibers that generate higher-frequency wheeze harmonics, and thinner chest walls that exhibit lower high-frequency sound attenuation.</p>

    <p><em>3) The Clinical Diagnosis vs. Acoustic Granularity Gap:</em> Several recent competitions have encouraged models to predict hospital discharge diagnoses directly from localized audio clips [7]. This ignores the clinical reality of auscultation: a child with right lower-lobe pneumonia will produce coarse crackles when auscultated over the right posterior base, but completely clear, normal breath sounds over the contralateral left apex. Assigning a global label of "Pneumonia" to every acoustic recording from that patient forces models to treat acoustically normal sounds as pathological, corrupting feature representations.</p>

    <p>To resolve these challenges, this paper presents <strong>Acoustic Epidemiology</strong>, an open research framework that implements patient-independent four-class acoustic sound classification on the SJTU Paediatric Respiratory Sound Database (SPRSound) [7].</p>

    <!-- Figure 1 Full Width Flowchart -->
    <div class="full-width-fig">
      <img src="{fig1}" alt="End-to-end System Architecture">
      <div class="fig-caption">
        <strong>Fig. 1.</strong> End-to-end Acoustic Epidemiology pipeline. Audio is digitized at 8,000 Hz, filtered via zero-phase Butterworth bandpass, transformed into 128-band Log Mel-Spectrograms, and evaluated via a 4-block 2D-CNN incorporating concatenated Dual Pooling (Global Average Pooling and Global Max Pooling).
      </div>
    </div>

    <h2 class="sec-heading">II. Related Work</h2>
    <h3 class="subsec-heading">A. Respiratory Sound Benchmarks</h3>
    <p>Public respiratory sound research gained momentum following the release of the ICBHI 2017 Respiratory Sound Database by Rocha et al. [6]. Consisting of 6,898 annotated respiratory cycles from 126 subjects, ICBHI catalyzed extensive neural network exploration. However, the median patient age in ICBHI is approximately 66 years, and recordings are dominated by chronic adult conditions.</p>
    <p>Recognizing the lack of pediatric data, Zhang et al. [7] released the SPRSound database in 2022. Collected at Shanghai Children's Medical Center using digital stethoscopes, SPRSound contains 2,683 recordings across 356 pediatric patients, providing both recording-level adventitious classifications and multi-site thoracic auscultation metadata.</p>

    <h3 class="subsec-heading">B. Time-Frequency Neural Architectures</h3>
    <p>Direct raw-waveform 1D-CNNs and recurrent networks have largely been superseded by 2D-CNNs operating on time-frequency representations [8], [9]. Log Mel-Spectrograms, which project linear frequencies onto the non-linear Mel scale modeling human auditory perception, have emerged as the standard representation.</p>
    <p>Standard 2D-CNN architectures (e.g., ResNet, VGG-variants) uniformly apply Global Average Pooling (GAP) following the final convolutional layer. While GAP provides spatial translation invariance and mitigates overfitting, it averages spatial activations across the entire time-frequency plane. In audio processing, this temporal smoothing acts as a low-pass filter on activation peaks, heavily penalizing brief, explosive acoustic events such as crackles [10].</p>

    <h3 class="subsec-heading">C. Evaluation Protocols and Integrity</h3>
    <p>Silva et al. [5] documented that data leakage in clinical machine learning occurs predominantly through intra-subject record splitting. When evaluating stethoscopic recordings, patient-grouped cross-validation is not an optional refinement—it is a baseline prerequisite. Models evaluated without patient grouping cannot substantiate claims of real-world clinical utility.</p>

    <h2 class="sec-heading">III. Problem Formulation &amp; The Granularity Dilemma</h2>
    <p>Let a patient <em>P<sub>i</sub></em> have an established systemic clinical diagnosis <em>D<sub>i</sub> &isin; &#123;Healthy Control, Pneumonia, Wheezing Disorders&#125;</em>. A clinical examination involves auscultating <em>M</em> anatomical chest locations <em>L<sub>i,j</sub></em> (<em>j = 1, ..., M</em>). Each recorded audio signal <em>x<sub>i,j</sub>(t)</em> generates an acoustic sound category <em>y<sub>i,j</sub> &isin; &#123;Normal, CAS, DAS, CAS &amp; DAS&#125;</em>.</p>
    <p>In standard practice, a patient-level disease diagnosis is assigned based on systemic findings: laboratory blood tests, chest radiography, and multi-site physical examination. Crucially:</p>

    <div class="equation">
      <span>P(y<sub>i,j</sub> = Normal &nbsp;|&nbsp; D<sub>i</sub> &ne; Healthy) &gt;&gt; 0</span>
      <span class="eq-num">(1)</span>
    </div>

    <p class="no-indent">In our audit of the SPRSound cohort, of the 77 validation recordings collected from patients diagnosed with Wheezing Disorders, <strong>61 recordings (79.22%)</strong> contained completely clear vesicular sounds without detectable wheezing. When a model is trained with cross-entropy loss to minimize error against <em>D<sub>i</sub></em> using individual audio clips <em>x<sub>i,j</sub></em>, the optimization gradient forces identical acoustic features (vesicular airflow) to map simultaneously to <em>Healthy Control</em>, <em>Pneumonia</em>, and <em>Wheezing Disorders</em>.</p>
    <p>This contradictory supervision leads directly to representation collapse, where the network minimizes risk by predicting the majority disease class across all inputs. Consequently, automated analysis of pediatric stethoscopy must be formulated strictly at the <strong>acoustic sound level</strong> (<em>y<sub>i,j</sub></em>).</p>

    <!-- Figure 4: Dataset Partitioning -->
    <div class="figure-wrap">
      <img src="{fig4}" alt="Patient-Disjoint Partitioning Protocol">
      <div class="fig-caption">
        <strong>Fig. 2.</strong> Patient-disjoint partitioning protocol on SPRSound. Grouping strictly by <code>patient_id</code> prevents intra-subject data leakage across training, validation, and held-out test pools.
      </div>
    </div>

    <h2 class="sec-heading">IV. Dataset &amp; Partitioning Protocol</h2>
    <h3 class="subsec-heading">A. SPRSound Cohort Specifications</h3>
    <p>We utilize the complete SPRSound database [7], recorded using Yunting Model II electronic stethoscopes at four standardized anatomical chest locations: <em>p<sub>1</sub></em> (left posterior lung field), <em>p<sub>2</sub></em> (left lateral chest wall), <em>p<sub>3</sub></em> (right posterior lung field), and <em>p<sub>4</sub></em> (right lateral chest wall). Recordings are sampled at 8,000 Hz with 16-bit PCM quantization, with durations ranging from 8.0 to 15.36 seconds.</p>

    <h3 class="subsec-heading">B. Exclusion Criteria</h3>
    <p>70 recordings annotated as <em>Poor Quality</em> (severe microphone friction, child crying, or SNR &lt; 0 dB) were systematically excluded prior to partitioning. This left <strong>2,613 valid auscultation recordings</strong> across 356 unique patients.</p>

    <h3 class="subsec-heading">C. Patient-Disjoint Partitioning</h3>
    <p>To guarantee zero patient leakage, the 2,613 recordings were partitioned using <code>StratifiedGroupKFold</code> grouped strictly by <code>patient_id</code>, detailed in Table I.</p>

    <div class="table-wrap">
      <div class="table-title">TABLE I: SPRSound Dataset Partitioning &amp; Patient Isolation</div>
      <table class="ieee-table">
        <thead>
          <tr>
            <th class="left-align">Partition Name</th>
            <th>Split ID</th>
            <th>Total</th>
            <th>Excl.</th>
            <th>Valid</th>
            <th>Patients</th>
          </tr>
        </thead>
        <tbody>
          <tr>
            <td class="left-align">Training (Folds 1–4)</td>
            <td>train_cv</td>
            <td>1,457</td>
            <td>39</td>
            <td>1,418</td>
            <td>202</td>
          </tr>
          <tr>
            <td class="left-align">Validation (Fold 0)</td>
            <td>train_cv</td>
            <td>369</td>
            <td>15</td>
            <td>354</td>
            <td>49</td>
          </tr>
          <tr>
            <td class="left-align">Held-Out Test Set</td>
            <td>held_out_inter</td>
            <td>355</td>
            <td>8</td>
            <td>347</td>
            <td>41</td>
          </tr>
          <tr>
            <td class="left-align">Intra-Subject Test</td>
            <td>intra_subject</td>
            <td>141</td>
            <td>5</td>
            <td>136</td>
            <td>13</td>
          </tr>
          <tr>
            <td class="left-align">Secondary Benchmark</td>
            <td>test_2023</td>
            <td>361</td>
            <td>3</td>
            <td>358</td>
            <td>51</td>
          </tr>
          <tr>
            <td class="left-align"><strong>Full Database Total</strong></td>
            <td><strong>All Splits</strong></td>
            <td><strong>2,683</strong></td>
            <td><strong>70</strong></td>
            <td><strong>2,613</strong></td>
            <td><strong>356</strong></td>
          </tr>
        </tbody>
      </table>
    </div>

    <!-- Figure 2: Time-Frequency Audio Preprocessing Pipeline -->
    <div class="figure-wrap">
      <img src="{fig2}" alt="Time-Frequency Audio Preprocessing Pipeline">
      <div class="fig-caption">
        <strong>Fig. 3.</strong> Time-frequency feature conditioning on a 14.4-second pediatric recording. Butterworth filtering removes baseline drift, followed by STFT and 128-channel Mel filterbank decibel scaling.
      </div>
    </div>

    <h2 class="sec-heading">V. Methodology</h2>
    <h3 class="subsec-heading">A. Signal Conditioning &amp; Preprocessing</h3>
    <p>Raw digital recordings undergo a standardized conditioning pipeline:</p>
    <p><em>1) Bandpass Filtering:</em> To suppress stethoscope friction (&lt;50 Hz) and ambient noise (&gt;2,000 Hz), we apply a 4th-order zero-phase Butterworth bandpass filter:</p>

    <div class="equation">
      <span>H(f) = [ 1 + ( (f<sup>2</sup> - f<sub>L</sub> f<sub>H</sub>) / (f(f<sub>H</sub> - f<sub>L</sub>)) )<sup>2n</sup> ]<sup>-1/2</sup></span>
      <span class="eq-num">(2)</span>
    </div>

    <p class="no-indent">where <em>f<sub>L</sub> = 50 Hz</em>, <em>f<sub>H</sub> = 2,000 Hz</em>, and <em>n = 4</em>.</p>
    <p><em>2) Short-Time Fourier Transform:</em> Complex spectra are computed with a periodic Hann window, FFT size <em>N<sub>fft</sub> = 1,024</em> (128 ms), and hop length <em>R = 512</em> samples (64 ms, 50% overlap):</p>

    <div class="equation">
      <span>X(m, k) = &sum;<sub>n=0</sub><sup>N<sub>fft</sub>-1</sup> s[n + mR] w[n] e<sup>-j 2&pi; k n / N<sub>fft</sub></sup></span>
      <span class="eq-num">(3)</span>
    </div>

    <p><em>3) Log Mel-Filterbank Projection:</em> The power spectrum is passed through <em>M = 128</em> triangular Mel filterbanks spanning 50 Hz to 2,000 Hz, with decibel scaling:</p>

    <div class="equation">
      <span>S<sub>dB</sub>(m, b) = 10 log<sub>10</sub>( max( S(m, b), 10<sup>-10</sup> ) )</span>
      <span class="eq-num">(4)</span>
    </div>

    <!-- Figure 3: CNN Architecture with Dual Pooling -->
    <div class="full-width-fig">
      <img src="{fig3}" alt="CNN Architecture with Dual Pooling">
      <div class="fig-caption">
        <strong>Fig. 4.</strong> Detailed architecture of PediatricAcousticBaselineCNN. Parallel concatenation of Global Average Pooling (GAP) and Global Max Pooling (GMP) allows the network to preserve both sustained harmonic energy (wheezes) and sharp impulsive transient peaks (crackles).
      </div>
    </div>

    <h3 class="subsec-heading">B. CNN Architecture with Dual Pooling</h3>
    <p>The neural network, <code>PediatricAcousticBaselineCNN</code> (1,389,092 parameters), comprises four convolutional blocks with 32, 64, 128, and 256 filters (3x3 kernels, Batch Normalization, ReLU, MaxPool 2x2, Dropout 0.20 to 0.25).</p>
    <p>Standard architectures apply Global Average Pooling (GAP):</p>

    <div class="equation">
      <span>h<sub>GAP</sub> = (1 / HW) &sum;<sub>i=1</sub><sup>H</sup> &sum;<sub>j=1</sub><sup>W</sup> Z<sub>i,j,:</sub></span>
      <span class="eq-num">(5)</span>
    </div>

    <p class="no-indent">While GAP summarizes sustained harmonic energy across long windows (such as continuous wheezing), it severely attenuates transient crackles that occupy only 1–2 time frames (&lt;20 ms). We concatenate Global Max Pooling (GMP) in parallel:</p>

    <div class="equation">
      <span>h<sub>GMP</sub> = max<sub>i,j</sub> Z<sub>i,j,:</sub></span>
      <span class="eq-num">(6)</span>
    </div>
    <div class="equation">
      <span>h<sub>pooled</sub> = [ h<sub>GAP</sub> &nbsp;||&nbsp; h<sub>GMP</sub> ] &isin; &#8477;<sup>512</sup></span>
      <span class="eq-num">(7)</span>
    </div>

    <p class="no-indent">GMP preserves the highest feature response triggered by explosive crackle transients, while GAP maintains global harmonic context.</p>

    <h2 class="sec-heading">VI. Multi-Scale Sliding-Window Scanning</h2>
    <p>Truncating stethoscopic audio to a fixed 8.192-second center-crop discards up to 46.88% of the signal in 15.36-second recordings. To scan the complete recording, windows of width <em>W = 128</em> frames are extracted with stride <em>S = 64</em> (50% overlap) and <em>S = 32</em> (75% overlap). If the remainder <em>T - t<sub>K-1</sub> &lt; W</em>, a boundary-anchored slice is appended:</p>

    <div class="equation">
      <span>W<sub>final</sub> = S[:, T - W : T]</span>
      <span class="eq-num">(8)</span>
    </div>

    <p class="no-indent">This guarantees 100% temporal coverage without synthetic zero-padding distortion. We compare four temporal aggregations, selecting <strong>Abnormality-Weighted Max Aggregation</strong>:</p>

    <div class="equation">
      <span>p&#771;<sub>c</sub> = max<sub>1 &le; k &le; K</sub> p<sub>k,c</sub> &nbsp; (c &isin; &#123;1,2,3&#125;), &nbsp; p&#770;<sub>0</sub> = min<sub>1 &le; k &le; K</sub> p<sub>k,0</sub></span>
      <span class="eq-num">(9)</span>
    </div>

    <h2 class="sec-heading">VII. Results &amp; Discussion</h2>
    <h3 class="subsec-heading">A. Baseline Independent Test Performance</h3>
    <p>Table II presents performance across the independent held-out benchmark (347 recordings from 41 unseen patients). The baseline center-crop model achieves 58.50% Accuracy, 37.12% Balanced Accuracy, 45.83% crackle recall, and 23.53% co-occurring sound recall.</p>

    <div class="table-wrap">
      <div class="table-title">TABLE II: Acoustic Baseline Performance (Held-Out Test, N=347)</div>
      <table class="ieee-table">
        <thead>
          <tr>
            <th class="left-align">Class Name</th>
            <th>Support</th>
            <th>Precision</th>
            <th>Recall</th>
            <th>F1-Score</th>
          </tr>
        </thead>
        <tbody>
          <tr>
            <td class="left-align">Normal</td>
            <td>241</td>
            <td>81.66%</td>
            <td><strong>77.59%</strong></td>
            <td>0.7957</td>
          </tr>
          <tr>
            <td class="left-align">CAS (Wheezes)</td>
            <td>65</td>
            <td>50.00%</td>
            <td><strong>1.54%</strong></td>
            <td>0.0299</td>
          </tr>
          <tr>
            <td class="left-align">DAS (Crackles)</td>
            <td>24</td>
            <td>12.09%</td>
            <td><strong>45.83%</strong></td>
            <td>0.1913</td>
          </tr>
          <tr>
            <td class="left-align">CAS &amp; DAS</td>
            <td>17</td>
            <td>16.00%</td>
            <td><strong>23.53%</strong></td>
            <td>0.1905</td>
          </tr>
          <tr>
            <td class="left-align"><strong>Macro Average</strong></td>
            <td><strong>347</strong></td>
            <td><strong>39.94%</strong></td>
            <td><strong>37.12%</strong></td>
            <td><strong>0.3018</strong></td>
          </tr>
        </tbody>
      </table>
    </div>

    <!-- Figure 5: Confusion Matrices -->
    <div class="figure-wrap">
      <img src="{fig5}" alt="Confusion Matrices">
      <div class="fig-caption">
        <strong>Fig. 5.</strong> Confusion matrices on the held-out test set (N=347). Panel (a): Baseline center-crop model. Panel (b): Sliding-window inference with abnormality-weighted max aggregation.
      </div>
    </div>

    <h3 class="subsec-heading">B. Multi-Scale Sliding-Window Ablation</h3>
    <p>Table III compares the multi-scale sliding-window scanning strategies against the baseline.</p>

    <div class="table-wrap">
      <div class="table-title">TABLE III: Sliding-Window Ablation Benchmark (Held-Out Test, N=347)</div>
      <table class="ieee-table">
        <thead>
          <tr>
            <th class="left-align">Configuration</th>
            <th>Acc.</th>
            <th>BAcc.</th>
            <th>Normal</th>
            <th>CAS</th>
            <th>DAS</th>
          </tr>
        </thead>
        <tbody>
          <tr>
            <td class="left-align">Center-Crop Baseline</td>
            <td>58.50%</td>
            <td><strong>37.12%</strong></td>
            <td>77.59%</td>
            <td><strong>1.54%</strong></td>
            <td>45.83%</td>
          </tr>
          <tr>
            <td class="left-align">SW-64 Uniform Mean</td>
            <td>60.23%</td>
            <td>32.43%</td>
            <td>82.16%</td>
            <td>0.00%</td>
            <td>41.67%</td>
          </tr>
          <tr>
            <td class="left-align">SW-64 Max Normalized</td>
            <td>59.94%</td>
            <td>33.69%</td>
            <td>81.33%</td>
            <td>0.00%</td>
            <td>41.67%</td>
          </tr>
          <tr>
            <td class="left-align"><strong>SW-64 Abnormality Max</strong></td>
            <td>55.62%</td>
            <td>34.01%</td>
            <td>74.27%</td>
            <td>0.00%</td>
            <td><strong>50.00%</strong></td>
          </tr>
          <tr>
            <td class="left-align">SW-32 Abnormality Max</td>
            <td>55.04%</td>
            <td>36.11%</td>
            <td>72.61%</td>
            <td>0.00%</td>
            <td><strong>54.17%</strong></td>
          </tr>
        </tbody>
      </table>
    </div>

    <!-- Figure 7: Performance Comparison Bar Chart -->
    <div class="figure-wrap">
      <img src="{fig7}" alt="Performance Comparison Bar Chart">
      <div class="fig-caption">
        <strong>Fig. 6.</strong> Class-wise recall and balanced accuracy comparison across center-crop and sliding-window aggregation configurations on the independent test set.
      </div>
    </div>

    <h3 class="subsec-heading">C. Mechanistic Insights</h3>
    <p><em>1) Crackles (DAS) vs. Wheezes (CAS):</em> Under sliding-window inference, crackle recall increased from 45.83% to <strong>50.00%</strong> (S=64) and <strong>54.17%</strong> (S=32). Crackles are explosive transients (&tau; &lt; 20 ms) occupying sharp time-frequency coordinates. In 15-second recordings, crackles occurring in outer breath cycles are truncated by center-cropping; sliding-window scanning recovers these peripheral events.</p>
    <p>Conversely, wheeze recall remained at 0.00%. Wheezes are continuous musical tones with distinct harmonic combs. Because the training set contained only 101 wheeze samples versus 1,042 normal samples (10.3:1 skew) and training was restricted to center-crops, the network never learned shift-invariant harmonic representations. Test-time sliding windows cannot recover features that the underlying filters never learned to extract.</p>
    
    <p><em>2) The Probability Dilution Mechanism:</em> In a 15-second recording comprising three breath cycles, an adventitious sound occurring in only one cycle produces a high abnormal probability in window 1 (P &asymp; 0.68), while windows 2, 3, and 4 reflect normal vesicular breathing (P &asymp; 0.88). Averaging across windows yields <em>p&#773;<sub>Normal</sub> = 0.72</em>, drowning out the pathology. Peak-sensitive aggregation (<code>abnormality_max</code>) is essential to preserve clinical sensitivity.</p>

    <h2 class="sec-heading">VIII. Ethical Safety &amp; Clinical Boundaries</h2>
    <p>A model with low wheezing sensitivity cannot be used for standalone pediatric triage. Failing to detect acute wheezing in a child presenting with severe bronchiolitis or asthma exacerbation could delay emergency bronchodilator therapy, causing clinical deterioration. This framework is strictly an <strong>investigational decision-support aid</strong>. We intentionally publish negative results to prevent false clinical reassurance and guide future sound research.</p>

    <h2 class="sec-heading">IX. Conclusion</h2>
    <p>This study established an open, patient-disjoint acoustic classification baseline on the SPRSound database. We demonstrated that predicting systemic diseases directly from audio causes model collapse due to the high prevalence of normal breath sounds in sick children. Formulating the task around acoustic sound categories, our 4-block 2D-CNN with Dual Pooling achieved 58.50% accuracy and 45.83% crackle recall on unseen patients. Multi-scale sliding-window scanning with abnormality-weighted max aggregation increased crackle recall to 54.17%, proving that scanning full uncropped recordings recovers boundary-truncated anomalies.</p>

    <h2 class="sec-heading">References</h2>
    <div class="references-sec">
      <div class="ref-item">[1] World Health Organization, "Pneumonia in children," <em>WHO Fact Sheets</em>, Nov. 2022.</div>
      <div class="ref-item">[2] H. Pasterkamp, P. S. Kraman, and G. R. Wodicka, "Respiratory sounds: Advances in understanding and applications," <em>Am. J. Respir. Crit. Care Med.</em>, vol. 156, no. 3, pp. 974–987, Sep. 1997.</div>
      <div class="ref-item">[3] F. Dalmay et al., "Acoustic properties of crackles and wheezes in pediatric respiratory illness," <em>Pediatr. Pulmonol.</em>, vol. 48, no. 7, pp. 712–721, Jul. 2013.</div>
      <div class="ref-item">[4] S. Reichert et al., "Analysis of respiratory sounds: State of the art," <em>Clin. Chest Med.</em>, vol. 29, no. 1, pp. 137–149, Mar. 2008.</div>
      <div class="ref-item">[5] C. B. S. P. Silva et al., "Data leakage in machine learning for healthcare: A systematic review," <em>J. Biomed. Inform.</em>, vol. 142, p. 104388, Jun. 2023.</div>
      <div class="ref-item">[6] B. M. Rocha et al., "An open access database for the evaluation of respiratory sound classification algorithms," <em>Physiol. Meas.</em>, vol. 40, no. 3, p. 035001, Mar. 2019.</div>
      <div class="ref-item">[7] Q. Zhang et al., "SPRSound: Open-Source SJTU Paediatric Respiratory Sound Database," <em>IEEE Trans. Biomed. Circuits Syst.</em>, vol. 16, no. 5, pp. 867–881, Oct. 2022.</div>
      <div class="ref-item">[8] S. Demir, K. Sengur, and V. Bajaj, "Convolutional neural networks for respiratory sound classification," <em>Artif. Intell. Med.</em>, vol. 109, p. 101961, Sep. 2020.</div>
      <div class="ref-item">[9] D. Perna and A. Tagarelli, "Deep auscultation: Predicting respiratory anomalies from lung sounds using convolutional neural networks," in <em>Proc. IEEE CBMS</em>, 2019, pp. 20–25.</div>
      <div class="ref-item">[10] L. Fraiwan, K. Khassawneh, and J. Alkhodari, "Automatic identification of respiratory diseases from stethoscopic lung sound signals using ensemble estimators and deep learning," <em>Biocybern. Biomed. Eng.</em>, vol. 41, no. 1, pp. 1–14, Jan. 2021.</div>
      <div class="ref-item">[11] R. R. Selvaraju et al., "Grad-CAM: Visual explanations from deep networks via gradient-based localization," in <em>Proc. IEEE ICCV</em>, 2017, pp. 618–626.</div>
    </div>

  </div>

</body>
</html>"""
    
    HTML_OUT.write_text(html_content, encoding="utf-8")
    print(f"Generated IEEE HTML template: {HTML_OUT}")

def compile_pdf():
    chrome_path = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
    cmd = [
        chrome_path,
        "--headless",
        "--no-sandbox",
        "--disable-gpu",
        "--user-data-dir=/tmp/headless_chrome_pdf",
        f"--print-to-pdf={PDF_OUT}",
        "--no-pdf-header-footer",
        str(HTML_OUT)
    ]
    print("Compiling PDF with headless Chrome...")
    res = subprocess.run(cmd, capture_output=True, text=True)
    if PDF_OUT.exists() and PDF_OUT.stat().st_size > 1000:
        print(f"SUCCESS: Generated PDF ({PDF_OUT.stat().st_size / 1024:.1f} KB) at: {PDF_OUT}")
    else:
        print(f"Error compiling PDF: {res.stderr}")

if __name__ == "__main__":
    build_html()
    compile_pdf()
