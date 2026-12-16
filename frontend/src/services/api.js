// Central API client. Every request to Django goes through apiRequest() or dedicated helpers.
import { API_BASE_URL, AUTH_CONFIG, DEMO_MODE } from '../config/config';
import { CLINICAL_PRESETS, DEMO_MODELS, DEMO_RECORDINGS } from './demoData';

const DEMO_RECORDINGS_KEY = 'ae_demo_recordings_v1';
const DEMO_ASSESSMENTS_KEY = 'ae_demo_assessments_v1';

// A friendly error type so the UI can react to the kind of failure.
// kind: 'config' | 'network' | 'http'
export class ApiError extends Error {
  constructor(message, { kind = 'http', status = null, data = null } = {}) {
    super(message);
    this.kind = kind;
    this.status = status;
    this.data = data;
  }
}

let accessToken = typeof window !== 'undefined' ? localStorage.getItem('ae_access_token') : null;
export const setAccessToken = (t) => {
  accessToken = t;
  if (typeof window !== 'undefined') {
    if (t) localStorage.setItem('ae_access_token', t);
    else localStorage.removeItem('ae_access_token');
  }
};

export function getAuthHeaders(explicitToken = null, isMultipart = false) {
  const activeToken =
    explicitToken ||
    (typeof window !== 'undefined' ? localStorage.getItem('ae_access_token') : null) ||
    accessToken;
  const headers = { Accept: 'application/json' };
  if (!isMultipart) {
    headers['Content-Type'] = 'application/json';
  }
  if (activeToken) {
    headers.Authorization = `Token ${activeToken}`;
  }
  return headers;
}

// Called when the server answers 401 for a signed-in user (expired session).
let onUnauthorized = null;
export const setUnauthorizedHandler = (fn) => {
  onUnauthorized = fn;
};

function getCookie(name) {
  const match = document.cookie.split('; ').find((c) => c.startsWith(`${name}=`));
  return match ? decodeURIComponent(match.split('=')[1]) : null;
}

function getDemoRecordingsStore() {
  if (typeof window === 'undefined') return [...DEMO_RECORDINGS];
  try {
    const saved = JSON.parse(sessionStorage.getItem(DEMO_RECORDINGS_KEY) || 'null');
    if (Array.isArray(saved) && saved.length > 0) return saved;
  } catch {
    // ignore storage errors
  }
  return [...DEMO_RECORDINGS];
}

function saveDemoRecording(rec) {
  if (typeof window === 'undefined') return;
  try {
    const current = getDemoRecordingsStore();
    const updated = [rec, ...current.filter((r) => r.id !== rec.id)];
    sessionStorage.setItem(DEMO_RECORDINGS_KEY, JSON.stringify(updated));
  } catch {
    // ignore storage errors
  }
}

function updateDemoRecordingPrediction(recordingId, key, val) {
  if (typeof window === 'undefined') return;
  try {
    const current = getDemoRecordingsStore();
    const updated = current.map((r) => (r.id === recordingId ? { ...r, [key]: val } : r));
    sessionStorage.setItem(DEMO_RECORDINGS_KEY, JSON.stringify(updated));
  } catch {
    // ignore storage errors
  }
}

function matchPresetByName(nameOrId) {
  const text = String(nameOrId || '').toLowerCase();
  if (text.includes('mixed') || (text.includes('cas') && text.includes('das'))) return CLINICAL_PRESETS[3];
  if (text.includes('crackle') || text.includes('das') || text.includes('pneumonia') || text.includes('p4')) {
    return CLINICAL_PRESETS[1];
  }
  if (text.includes('normal') || text.includes('healthy') || text.includes('clear') || text.includes('p3')) {
    return CLINICAL_PRESETS[2];
  }
  return CLINICAL_PRESETS[0];
}

// Pull a readable message out of a Django REST Framework error body.
function messageFromData(data, fallback) {
  if (!data || typeof data !== 'object') return fallback;
  if (typeof data.detail === 'string') return data.detail;
  if (typeof data.error === 'string') return data.error;
  if (typeof data.message === 'string') return data.message;
  if (Array.isArray(data.non_field_errors) && data.non_field_errors.length > 0) {
    return data.non_field_errors[0];
  }
  for (const [field, val] of Object.entries(data)) {
    if (Array.isArray(val) && typeof val[0] === 'string') {
      return `${field.replace(/_/g, ' ')}: ${val[0]}`;
    }
    if (typeof val === 'string') {
      return val;
    }
  }
  return fallback;
}

async function fetchWithTimeout(url, options = {}, timeoutMs = 4500) {
  const controller = new AbortController();
  const id = setTimeout(() => controller.abort(), timeoutMs);
  try {
    return await fetch(url, { ...options, signal: controller.signal });
  } finally {
    clearTimeout(id);
  }
}

export async function apiRequest(path, { method = 'GET', body, auth = true } = {}) {
  if (!API_BASE_URL) {
    throw new ApiError('VITE_API_BASE_URL is not set. Check your .env file.', { kind: 'config' });
  }
  const headers = { Accept: 'application/json' };
  if (body) headers['Content-Type'] = 'application/json';

  if (AUTH_CONFIG.mode === 'token' && auth && accessToken && AUTH_CONFIG.tokenScheme) {
    headers.Authorization = `${AUTH_CONFIG.tokenScheme} ${accessToken}`;
  }
  if (AUTH_CONFIG.mode === 'cookie' && method !== 'GET') {
    const csrf = getCookie('csrftoken');
    if (csrf) headers['X-CSRFToken'] = csrf;
  }

  let response;
  try {
    response = await fetchWithTimeout(`${API_BASE_URL}${path}`, {
      method,
      headers,
      body: body ? JSON.stringify(body) : undefined,
      credentials: AUTH_CONFIG.mode === 'cookie' ? 'include' : 'omit',
    });
  } catch {
    throw new ApiError(
      'Cannot reach the server. Check that the backend is running and that CORS allows this origin.',
      { kind: 'network' },
    );
  }

  let data = null;
  try {
    data = await response.json();
  } catch {
    /* empty or non-JSON body */
  }

  if (!response.ok) {
    if (response.status === 401 && auth && onUnauthorized) onUnauthorized();
    throw new ApiError(messageFromData(data, `Request failed (${response.status}).`), {
      status: response.status,
      data,
    });
  }
  return data;
}

export async function getApiIndex() {
  const url = `${API_BASE_URL.replace(/\/+$/, '')}/api/v1/`;
  try {
    const response = await fetchWithTimeout(url, {
      method: 'GET',
      headers: { Accept: 'application/json' },
    });
    const data = await response.json();
    return { success: response.ok, data, statusCode: response.status };
  } catch (err) {
    return { success: false, error: err.message };
  }
}

export async function loginUser(username, password) {
  const url = `${API_BASE_URL.replace(/\/+$/, '')}/api/v1/auth/login/`;
  try {
    const response = await fetchWithTimeout(url, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json', Accept: 'application/json' },
      body: JSON.stringify({ username, password }),
    });
    const data = await response.json();
    return { success: response.ok, data, statusCode: response.status };
  } catch (err) {
    return { success: false, error: err.message };
  }
}

export async function registerUser(registrationData) {
  const url = `${API_BASE_URL.replace(/\/+$/, '')}/api/v1/auth/register/`;
  try {
    const response = await fetchWithTimeout(url, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json', Accept: 'application/json' },
      body: JSON.stringify(registrationData),
    });
    const data = await response.json();
    return { success: response.ok, data, statusCode: response.status };
  } catch (err) {
    return { success: false, error: err.message };
  }
}

/**
 * Uploads audio recording via multipart/form-data with token authorization.
 * Accepts either a pre-constructed FormData or a File/Blob with optional metadata dict.
 */
export async function uploadAudioRecording(formDataOrFile, metadataOrToken, explicitToken) {
  const url = `${API_BASE_URL.replace(/\/+$/, '')}/api/v1/recordings/`;
  let formData;
  let token;

  if (formDataOrFile instanceof FormData) {
    formData = formDataOrFile;
    token = metadataOrToken;
  } else {
    formData = new FormData();
    formData.append('audio_file', formDataOrFile);
    if (metadataOrToken && typeof metadataOrToken === 'object') {
      if (metadataOrToken.anatomical_location) {
        formData.append('anatomical_location', metadataOrToken.anatomical_location);
      }
      if (metadataOrToken.patient_age_group) {
        formData.append('patient_age_group', metadataOrToken.patient_age_group);
      }
      if (metadataOrToken.patient_pseudo_id) {
        formData.append('patient_pseudo_id', metadataOrToken.patient_pseudo_id);
      }
    }
    token = explicitToken;
  }

  try {
    if (!DEMO_MODE || accessToken) {
      const response = await fetchWithTimeout(url, {
        method: 'POST',
        headers: getAuthHeaders(token, true),
        body: formData,
      }, 6500);

      let data = null;
      try {
        data = await response.json();
      } catch {
        /* non-JSON */
      }

      if (response.ok) {
        const recording = data?.recording || data;
        return { success: true, data: recording, rawData: data, statusCode: response.status, error: null };
      }

      if (!DEMO_MODE) {
        let errorMsg = `HTTP ${response.status}`;
        if (response.status === 401) {
          errorMsg = 'Not logged in. Please log out and log back in, then try again.';
        } else if (response.status === 403) {
          errorMsg = 'Permission denied. Your account does not have upload rights.';
        } else if (data) {
          const fieldError = data?.audio_file?.[0] || data?.non_field_errors?.[0];
          const detailError = data?.detail || data?.error || data?.message;
          const allErrors = Object.values(data || {})
            .flat()
            .filter((v) => typeof v === 'string')
            .join(' | ');
          errorMsg = fieldError || detailError || allErrors || `Upload failed (${response.status})`;
        }
        return { success: false, data: null, rawData: data, statusCode: response.status, error: errorMsg };
      }
    }
  } catch (err) {
    if (!DEMO_MODE) return { success: false, error: err.message };
  }

  // Demo / offline fallback
  const file = formData.get('audio_file');
  const filename = file?.name || 'pediatric_auscultation.wav';
  const simRecording = {
    id: `rec-sim-${Date.now()}`,
    original_filename: filename,
    anatomical_location: formData.get('anatomical_location') || 'POSTERIOR_UPPER_LEFT',
    patient_age_group: formData.get('patient_age_group') || 'TODDLER',
    patient_pseudo_id: formData.get('patient_pseudo_id') || 'PED-2026-08',
    file_size_bytes: file?.size || 131244,
    duration_seconds: 8.2,
    sample_rate: 8000,
    channels: 1,
    file_format: 'wav',
    created_at: new Date().toISOString(),
    is_simulated: true,
  };
  saveDemoRecording(simRecording);
  return { success: true, data: simRecording, rawData: simRecording, statusCode: 201, error: null, isSimulated: true };
}

/**
 * Fetches recordings permitted to the authenticated user
 */
export async function fetchRecordings(token) {
  const url = `${API_BASE_URL.replace(/\/+$/, '')}/api/v1/recordings/`;
  try {
    if (!DEMO_MODE || accessToken) {
      const response = await fetchWithTimeout(url, {
        method: 'GET',
        headers: getAuthHeaders(token),
      });
      if (response.ok) {
        const data = await response.json();
        return { success: true, data, statusCode: response.status };
      }
      if (!DEMO_MODE) {
        const data = await response.json().catch(() => ({}));
        return { success: false, data, statusCode: response.status };
      }
    }
  } catch (err) {
    if (!DEMO_MODE) return { success: false, error: err.message };
  }

  return { success: true, data: getDemoRecordingsStore(), statusCode: 200, isSimulated: true };
}

/**
 * Requests ML inference for a recording (Model A - Acoustic Sound Classification)
 */
export async function requestPrediction(recordingId, token) {
  if (!String(recordingId).startsWith('rec-demo-') && !String(recordingId).startsWith('rec-sim-')) {
    const url = `${API_BASE_URL.replace(/\/+$/, '')}/api/v1/recordings/${recordingId}/predict/`;
    try {
      const response = await fetchWithTimeout(url, {
        method: 'POST',
        headers: getAuthHeaders(token),
      }, 8000);
      const data = await response.json().catch(() => ({}));
      if (response.ok || !DEMO_MODE) {
        return {
          success: response.ok,
          data,
          statusCode: response.status,
          isModelUnavailable: response.status === 503,
          isInvalidAudio: response.status === 400,
          errorMessage: response.ok ? null : data.error || data.detail || data.message || 'Inference request failed',
        };
      }
    } catch (err) {
      if (!DEMO_MODE) {
        return {
          success: false,
          error: err.message,
          isNetworkError: true,
          errorMessage: `Network error connecting to inference endpoint: ${err.message}`,
        };
      }
    }
  }

  // Demo / offline prediction lookup or synthesis
  const store = getDemoRecordingsStore();
  const rec = store.find((r) => r.id === recordingId);
  if (rec?.latest_prediction) {
    return { success: true, data: rec.latest_prediction, statusCode: 200, isSimulated: true };
  }

  const preset = matchPresetByName(rec?.original_filename || recordingId);
  const simPred = {
    id: `pred-sim-${Date.now()}`,
    recording_id: recordingId,
    predicted_class: preset.code,
    confidence_score: preset.confidence,
    probability_scores: preset.probabilities,
    inference_duration_ms: 38,
    model_version_str: 'sprsound-cnn-v1-fold0',
    is_simulated: true,
  };
  updateDemoRecordingPrediction(recordingId, 'latest_prediction', simPred);
  return { success: true, data: simPred, statusCode: 200, isSimulated: true };
}

export async function fetchPrediction(predictionId, token) {
  const url = `${API_BASE_URL.replace(/\/+$/, '')}/api/v1/predictions/${predictionId}/`;
  try {
    const response = await fetchWithTimeout(url, {
      method: 'GET',
      headers: getAuthHeaders(token),
    });
    const data = await response.json();
    return { success: response.ok, data, statusCode: response.status };
  } catch (err) {
    return { success: false, error: err.message };
  }
}

export async function fetchRecordingPredictions(recordingId, token) {
  const url = `${API_BASE_URL.replace(/\/+$/, '')}/api/v1/recordings/${recordingId}/predictions/`;
  try {
    const response = await fetchWithTimeout(url, {
      method: 'GET',
      headers: getAuthHeaders(token),
    });
    const data = await response.json();
    return { success: response.ok, data, statusCode: response.status };
  } catch (err) {
    return { success: false, error: err.message };
  }
}

/**
 * Requests Grad-CAM explanation for a prediction
 */
export async function requestExplanation(predictionId, token, method = 'GRAD_CAM') {
  if (!String(predictionId).startsWith('pred-demo-') && !String(predictionId).startsWith('pred-sim-')) {
    const url = `${API_BASE_URL.replace(/\/+$/, '')}/api/v1/predictions/${predictionId}/explanations/`;
    try {
      const response = await fetchWithTimeout(url, {
        method: 'POST',
        headers: getAuthHeaders(token),
        body: JSON.stringify({ method }),
      }, 8000);
      const data = await response.json().catch(() => ({}));
      if (response.ok || !DEMO_MODE) {
        return {
          success: response.ok,
          data,
          statusCode: response.status,
          isUnsupported: response.status === 503,
          errorMessage: response.ok ? null : data.error || data.message || data.detail || 'Explanation request failed',
        };
      }
    } catch (err) {
      if (!DEMO_MODE) {
        return {
          success: false,
          error: err.message,
          isNetworkError: true,
          errorMessage: `Network error requesting explanation: ${err.message}`,
        };
      }
    }
  }

  return {
    success: true,
    data: {
      id: `expl-sim-${Date.now()}`,
      prediction_id: predictionId,
      method,
      target_layer: 'conv2d_last_block',
      artifact_path: null,
      is_simulated: true,
    },
    statusCode: 201,
    isSimulated: true,
  };
}

export async function fetchPredictionExplanations(predictionId, token) {
  const url = `${API_BASE_URL.replace(/\/+$/, '')}/api/v1/predictions/${predictionId}/explanations/`;
  try {
    const response = await fetchWithTimeout(url, {
      method: 'GET',
      headers: getAuthHeaders(token),
    });
    const data = await response.json();
    return { success: response.ok, data, statusCode: response.status };
  } catch (err) {
    return { success: false, error: err.message };
  }
}

export async function fetchExplanation(explanationId, token) {
  const url = `${API_BASE_URL.replace(/\/+$/, '')}/api/v1/explanations/${explanationId}/`;
  try {
    const response = await fetchWithTimeout(url, {
      method: 'GET',
      headers: getAuthHeaders(token),
    });
    const data = await response.json();
    return { success: response.ok, data, statusCode: response.status };
  } catch (err) {
    return { success: false, error: err.message };
  }
}

export async function fetchActiveModel() {
  const url = `${API_BASE_URL.replace(/\/+$/, '')}/api/v1/models/active/`;
  try {
    const response = await fetchWithTimeout(url, {
      method: 'GET',
      headers: { Accept: 'application/json' },
    });
    if (response.ok) {
      const data = await response.json();
      return { success: true, data, statusCode: response.status, isModelDeployed: true };
    }
    if (!DEMO_MODE) return { success: false, statusCode: response.status, isModelDeployed: false };
  } catch (err) {
    if (!DEMO_MODE) return { success: false, error: err.message };
  }
  return { success: true, data: DEMO_MODELS[0], statusCode: 200, isModelDeployed: true, isSimulated: true };
}

export async function fetchModels() {
  const url = `${API_BASE_URL.replace(/\/+$/, '')}/api/v1/models/`;
  try {
    const response = await fetchWithTimeout(url, {
      method: 'GET',
      headers: { Accept: 'application/json' },
    });
    if (response.ok) {
      const data = await response.json();
      return { success: true, data, statusCode: response.status };
    }
    if (!DEMO_MODE) return { success: false, statusCode: response.status };
  } catch (err) {
    if (!DEMO_MODE) return { success: false, error: err.message };
  }
  return { success: true, data: DEMO_MODELS, statusCode: 200, isSimulated: true };
}

/**
 * Submits clinician human review
 * POST /api/v1/predictions/<predictionId>/assessments/
 */
export async function submitAssessment(predictionId, assessmentData, token) {
  if (!String(predictionId).startsWith('pred-demo-') && !String(predictionId).startsWith('pred-sim-')) {
    const url = `${API_BASE_URL.replace(/\/+$/, '')}/api/v1/predictions/${predictionId}/assessments/`;
    try {
      const response = await fetchWithTimeout(url, {
        method: 'POST',
        headers: getAuthHeaders(token),
        body: JSON.stringify(assessmentData),
      });
      const data = await response.json().catch(() => ({}));
      if (response.ok || !DEMO_MODE) {
        return { success: response.ok, data, statusCode: response.status };
      }
    } catch (err) {
      if (!DEMO_MODE) return { success: false, error: err.message };
    }
  }

  const record = {
    id: `assm-sim-${Date.now()}`,
    prediction_id: predictionId,
    ...assessmentData,
    created_at: new Date().toISOString(),
    is_simulated: true,
  };
  if (typeof window !== 'undefined') {
    try {
      const existing = JSON.parse(sessionStorage.getItem(DEMO_ASSESSMENTS_KEY) || '{}');
      existing[predictionId] = record;
      sessionStorage.setItem(DEMO_ASSESSMENTS_KEY, JSON.stringify(existing));
    } catch {
      // ignore storage errors
    }
  }
  return { success: true, data: record, statusCode: 201, isSimulated: true };
}

export async function fetchAssessmentsForPrediction(predictionId, token) {
  if (!String(predictionId).startsWith('pred-demo-') && !String(predictionId).startsWith('pred-sim-')) {
    const url = `${API_BASE_URL.replace(/\/+$/, '')}/api/v1/predictions/${predictionId}/assessments/`;
    try {
      const response = await fetchWithTimeout(url, {
        method: 'GET',
        headers: getAuthHeaders(token),
      });
      if (response.ok) {
        const data = await response.json();
        return { success: true, data };
      }
    } catch {
      // fallback below
    }
  }
  if (typeof window !== 'undefined') {
    try {
      const existing = JSON.parse(sessionStorage.getItem(DEMO_ASSESSMENTS_KEY) || '{}');
      if (existing[predictionId]) return { success: true, data: [existing[predictionId]], isSimulated: true };
    } catch {
      // ignore
    }
  }
  return { success: true, data: [], isSimulated: true };
}

// =======================================================================
// Disease Prediction API (Model B — separate from sound classification)
// =======================================================================

export async function requestDiseasePrediction(recordingId, token) {
  if (!String(recordingId).startsWith('rec-demo-') && !String(recordingId).startsWith('rec-sim-')) {
    const url = `${API_BASE_URL.replace(/\/+$/, '')}/api/v1/recordings/${recordingId}/predict-disease/`;
    try {
      const response = await fetchWithTimeout(url, {
        method: 'POST',
        headers: getAuthHeaders(token),
      }, 8000);
      const data = await response.json().catch(() => ({}));
      if (response.ok || !DEMO_MODE) {
        return {
          success: response.ok,
          data,
          statusCode: response.status,
          isDiseaseModelUnavailable: response.status === 503 || response.status === 500,
          errorMessage: response.ok ? null : data.error || data.detail || data.message || 'Disease inference request failed',
        };
      }
    } catch (err) {
      if (!DEMO_MODE) {
        return {
          success: false,
          error: err.message,
          isDiseaseModelUnavailable: true,
          errorMessage: `Network error connecting to disease inference endpoint: ${err.message}`,
        };
      }
    }
  }

  const store = getDemoRecordingsStore();
  const rec = store.find((r) => r.id === recordingId);
  if (rec?.latest_disease_prediction) {
    return { success: true, data: rec.latest_disease_prediction, statusCode: 200, isSimulated: true };
  }

  const preset = matchPresetByName(rec?.original_filename || recordingId);
  const simDis = {
    id: `dis-sim-${Date.now()}`,
    recording_id: recordingId,
    predicted_disease: preset.disease,
    confidence_score: preset.diseaseConfidence,
    probability_scores: preset.diseaseProbabilities,
    is_simulated: true,
  };
  updateDemoRecordingPrediction(recordingId, 'latest_disease_prediction', simDis);
  return { success: true, data: simDis, statusCode: 200, isSimulated: true };
}

export async function fetchActiveDiseaseModel() {
  const url = `${API_BASE_URL.replace(/\/+$/, '')}/api/v1/models/disease/active/`;
  try {
    const response = await fetchWithTimeout(url, {
      method: 'GET',
      headers: { Accept: 'application/json' },
    });
    if (response.ok) {
      const data = await response.json();
      return { success: true, data, statusCode: response.status, isDiseaseModelDeployed: true };
    }
    if (!DEMO_MODE) return { success: false, statusCode: response.status, isDiseaseModelDeployed: false };
  } catch (err) {
    if (!DEMO_MODE) return { success: false, error: err.message, isDiseaseModelDeployed: false };
  }
  return { success: true, data: DEMO_MODELS[1], statusCode: 200, isDiseaseModelDeployed: true, isSimulated: true };
}

export { API_BASE_URL };
