import os
import time
import logging
import threading
import numpy as np
from django.conf import settings
from rest_framework.exceptions import APIException
from rest_framework import status
from ml_inference.models import ModelVersion, ModelStatus, ModelTaskType, Prediction, PredictionStatus
from ml_inference.disease_service import DiseaseInferenceService

logger = logging.getLogger(__name__)


class ServiceUnavailable(APIException):
    status_code = status.HTTP_503_SERVICE_UNAVAILABLE
    default_detail = 'The ML inference service is currently unavailable.'
    default_code = 'service_unavailable'


class ModelCache:
    """
    Thread-safe in-memory cache for the loaded deep learning model.
    Avoids re-loading model weights from disk on every HTTP request.
    """
    _lock = threading.Lock()
    _cached_model = None
    _cached_version_id = None
    _cached_mtime = None

    @classmethod
    def get_model(cls, model_version):
        """
        Retrieves the cached model if it matches model_version and disk mtime;
        otherwise loads the artifact and updates the cache.
        """
        artifact_full_path = cls.resolve_artifact_path(model_version.artifact_path)
        if not os.path.exists(artifact_full_path):
            cls.clear()
            return None

        current_mtime = os.path.getmtime(artifact_full_path)

        with cls._lock:
            if (
                cls._cached_model is not None
                and cls._cached_version_id == model_version.id
                and cls._cached_mtime == current_mtime
            ):
                return cls._cached_model

            # Load the model using TensorFlow/Keras
            try:
                import tensorflow as tf
                # Disable excessive TensorFlow warning logs
                os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
                loaded = tf.keras.models.load_model(artifact_full_path, compile=False)
                cls._cached_model = loaded
                cls._cached_version_id = model_version.id
                cls._cached_mtime = current_mtime
                logger.info(
                    "Model %s loaded successfully from %s", 
                    model_version.version, 
                    artifact_full_path
                )
                return cls._cached_model
            except Exception as exc:
                cls.clear()
                logger.error("Failed to load model artifact from %s: %s", artifact_full_path, exc)
                raise

    @classmethod
    def clear(cls):
        """Clears the cached model instance."""
        with cls._lock:
            cls._cached_model = None
            cls._cached_version_id = None
            cls._cached_mtime = None

    @staticmethod
    def resolve_artifact_path(path_str):
        if not path_str:
            return ""
        if os.path.isabs(path_str):
            return path_str
        project_root = settings.BASE_DIR.parent
        return os.path.join(project_root, path_str)


class AudioPreprocessor:
    """
    Standardized acoustic preprocessing pipeline.
    Transforms raw audio into time-frequency representations (Mel-Spectrograms)
    according to verified model configuration.
    """

    @classmethod
    def load_audio(cls, file_path, target_sr=None):
        """
        Loads audio file safely using soundfile, converting to mono if stereo.
        """
        import soundfile as sf
        audio, sr = sf.read(file_path, dtype='float32')

        # Convert to mono if multi-channel
        if audio.ndim > 1:
            audio = np.mean(audio, axis=1)

        # Resample if target_sr is specified and different from native sample rate
        if target_sr and target_sr != sr:
            try:
                import scipy.signal
                num_samples = int(len(audio) * float(target_sr) / sr)
                audio = scipy.signal.resample(audio, num_samples)
                sr = target_sr
            except Exception as exc:
                logger.warning("Scipy resampling failed, keeping original sample rate: %s", exc)

        return audio, sr

    @classmethod
    def compute_mel_spectrogram(
        cls, 
        audio, 
        sr=16000, 
        n_mels=128, 
        n_fft=1024, 
        hop_length=512, 
        f_min=50.0, 
        f_max=2000.0,
        to_db=True,
        apply_bandpass=False,
        normalization=None,
        top_db=80.0,
        filter_order=5
    ):
        """
        Generates 2D Mel-Spectrogram energy distribution from 1D temporal pressure wave.
        Supports zero-phase Butterworth bandpass, decibel scaling, and min-max normalization.
        """
        # Optional zero-phase Butterworth bandpass filter
        if apply_bandpass:
            try:
                import scipy.signal
                nyquist = sr / 2.0
                low = max(0.001, f_min / nyquist)
                high = min(0.999, f_max / nyquist)
                padlen = 3 * (2 * filter_order)
                if len(audio) > padlen and low < high:
                    sos = scipy.signal.butter(filter_order, [low, high], btype='bandpass', output='sos')
                    audio = scipy.signal.sosfiltfilt(sos, audio).astype(np.float32)
            except Exception as exc:
                logger.warning("Butterworth filtering failed, using unfiltered audio: %s", exc)

        try:
            import librosa
            mel_spec = librosa.feature.melspectrogram(
                y=audio,
                sr=sr,
                n_fft=n_fft,
                hop_length=hop_length,
                n_mels=n_mels,
                fmin=f_min,
                fmax=f_max,
                power=2.0
            )
            if to_db:
                mel_spec = librosa.power_to_db(mel_spec, ref=np.max, top_db=top_db)

            if normalization == 'minmax_01':
                mel_spec = np.clip((mel_spec + top_db) / top_db, 0.0, 1.0)
            elif normalization == 'standard':
                mel_spec = (mel_spec - np.mean(mel_spec)) / (np.std(mel_spec) + 1e-7)

            if np.isnan(mel_spec).any() or np.isinf(mel_spec).any():
                raise ValueError("Mel-spectrogram extraction generated NaN or infinite values.")

            return mel_spec.astype(np.float32)
        except ImportError:
            # Fallback using standard numpy/scipy if librosa is not yet loaded
            return cls._fallback_stft_spectrogram(audio, sr, n_mels, n_fft, hop_length)

    @staticmethod
    def _fallback_stft_spectrogram(audio, sr, n_mels, n_fft, hop_length):
        from scipy import signal
        _, _, Zxx = signal.stft(audio, fs=sr, nperseg=n_fft, noverlap=n_fft - hop_length)
        magnitude = np.abs(Zxx)
        # Interpolate or truncate to n_mels bins
        if magnitude.shape[0] > n_mels:
            magnitude = magnitude[:n_mels, :]
        elif magnitude.shape[0] < n_mels:
            pad = np.zeros((n_mels - magnitude.shape[0], magnitude.shape[1]))
            magnitude = np.vstack([magnitude, pad])
        return 20 * np.log10(np.maximum(magnitude, 1e-6))

    @classmethod
    def validate_preprocessing_config(cls, config):
        """
        Validates model-specific preprocessing configuration dictionary.
        Prevents silent use of incompatible defaults and verifies required acoustic keys.
        """
        if config is None:
            config = {}
        if not isinstance(config, dict):
            raise ValueError(f"Preprocessing configuration must be a dictionary, got {type(config).__name__}.")

        required_keys = ['sample_rate', 'n_mels', 'n_fft', 'hop_length']
        missing_keys = [k for k in required_keys if k not in config]
        if missing_keys:
            # If config is completely empty, provide clear guidance
            if not config:
                logger.warning(
                    "Preprocessing configuration is empty. Applying fallback defaults for backward compatibility."
                )
            else:
                raise ValueError(
                    f"Model preprocessing configuration error: Missing required parameter(s): {', '.join(missing_keys)}. "
                    "A model must explicitly define its verified acoustic feature settings."
                )

        if 'normalization' in config and config['normalization'] not in ('minmax_01', 'standard', 'none', None):
            raise ValueError(
                f"Invalid normalization method '{config['normalization']}'. "
                "Supported methods: 'minmax_01', 'standard', 'none', or null."
            )

        return config

    @classmethod
    def prepare_cnn_input(cls, audio_path, config=None, expected_shape=None):
        """
        Orchestrates full feature extraction, dimension validation, and tensor formatting.
        Enforces model-specific configuration and rejects invalid numerical values.
        """
        validated_config = cls.validate_preprocessing_config(config)

        target_sr = validated_config.get('sample_rate', 16000)
        n_mels = validated_config.get('n_mels', 128)
        n_fft = validated_config.get('n_fft', 1024)
        hop_length = validated_config.get('hop_length', 512)
        f_min = validated_config.get('f_min', 50.0)
        f_max = validated_config.get('f_max', 2000.0)
        apply_bandpass = validated_config.get('apply_bandpass', False)
        normalization = validated_config.get('normalization', None)
        top_db = validated_config.get('top_db', 80.0)
        filter_order = validated_config.get('filter_order', 5)

        # 1. Load audio
        audio, sr = cls.load_audio(audio_path, target_sr=target_sr)
        if len(audio) == 0:
            raise ValueError("Audio recording stream is empty.")

        # 2. Extract Mel-Spectrogram
        mel_spec = cls.compute_mel_spectrogram(
            audio=audio,
            sr=sr,
            n_mels=n_mels,
            n_fft=n_fft,
            hop_length=hop_length,
            f_min=f_min,
            f_max=f_max,
            to_db=True,
            apply_bandpass=apply_bandpass,
            normalization=normalization,
            top_db=top_db,
            filter_order=filter_order
        )

        # 3. Add batch and channel dimensions for 2D-CNN: (batch, height, width, channels)
        # Shape: (1, n_mels, time_steps, 1)
        input_tensor = np.expand_dims(mel_spec, axis=(0, -1))

        # 4. If the model specifies a fixed input shape, adjust or pad time axis
        if expected_shape and len(expected_shape) == 4:
            target_h, target_w = expected_shape[1], expected_shape[2]
            if target_h and input_tensor.shape[1] != target_h:
                # Adjust height/mel bands
                input_tensor = input_tensor[:, :target_h, :, :]
            if target_w:
                current_w = input_tensor.shape[2]
                if current_w < target_w:
                    # Symmetric center-pad time dimension with zeros
                    pad_w = target_w - current_w
                    pad_left = pad_w // 2
                    pad_right = pad_w - pad_left
                    input_tensor = np.pad(input_tensor, ((0, 0), (0, 0), (pad_left, pad_right), (0, 0)), mode='constant')
                elif current_w > target_w:
                    # Center-crop time dimension
                    crop_start = (current_w - target_w) // 2
                    input_tensor = input_tensor[:, :, crop_start:crop_start + target_w, :]

        # 5. Numerical integrity and dimension validation
        if input_tensor.ndim != 4:
            raise ValueError(f"Input tensor dimension error: expected 4D tensor, got shape {input_tensor.shape}.")

        if np.isnan(input_tensor).any() or np.isinf(input_tensor).any():
            raise ValueError("Preprocessed input tensor contains NaN or Inf values.")

        return input_tensor.astype(np.float32)

    @classmethod
    def prepare_sliding_windows(cls, audio_path, config=None, expected_shape=None, stride=None):
        """
        Extracts overlapping (N, H, W, 1) Mel-spectrogram windows covering the full
        recording so adventitious events near the start or end are never clipped.
        """
        validated_config = cls.validate_preprocessing_config(config)

        target_sr = validated_config.get('sample_rate', 16000)
        n_mels = validated_config.get('n_mels', 128)
        n_fft = validated_config.get('n_fft', 1024)
        hop_length = validated_config.get('hop_length', 512)
        f_min = validated_config.get('f_min', 50.0)
        f_max = validated_config.get('f_max', 2000.0)
        apply_bandpass = validated_config.get('apply_bandpass', False)
        normalization = validated_config.get('normalization', None)
        top_db = validated_config.get('top_db', 80.0)
        filter_order = validated_config.get('filter_order', 5)

        audio, sr = cls.load_audio(audio_path, target_sr=target_sr)
        if len(audio) == 0:
            raise ValueError("Audio recording stream is empty.")

        mel_spec = cls.compute_mel_spectrogram(
            audio=audio,
            sr=sr,
            n_mels=n_mels,
            n_fft=n_fft,
            hop_length=hop_length,
            f_min=f_min,
            f_max=f_max,
            to_db=True,
            apply_bandpass=apply_bandpass,
            normalization=normalization,
            top_db=top_db,
            filter_order=filter_order,
        )

        target_h = expected_shape[1] if (expected_shape and len(expected_shape) == 4 and expected_shape[1]) else n_mels
        target_w = expected_shape[2] if (expected_shape and len(expected_shape) == 4 and expected_shape[2]) else None

        if mel_spec.shape[0] > target_h:
            mel_spec = mel_spec[:target_h, :]

        total_w = mel_spec.shape[1]
        if not target_w or total_w <= target_w:
            if target_w and total_w < target_w:
                pad_w = target_w - total_w
                pad_left = pad_w // 2
                pad_right = pad_w - pad_left
                mel_spec = np.pad(mel_spec, ((0, 0), (pad_left, pad_right)), mode='constant')
            tensor = np.expand_dims(mel_spec, axis=(0, -1))
            return tensor.astype(np.float32)

        step = stride or max(1, target_w // 2)
        starts = list(range(0, total_w - target_w + 1, step))
        if starts[-1] != total_w - target_w:
            starts.append(total_w - target_w)

        windows = np.stack([mel_spec[:, s:s + target_w] for s in starts], axis=0)[..., np.newaxis]
        if np.isnan(windows).any() or np.isinf(windows).any():
            raise ValueError("Preprocessed sliding-window tensor contains NaN or Inf values.")
        return windows.astype(np.float32)


class InferenceService:
    """
    Clean inference orchestration interface for Acoustic Epidemiology.
    Guarantees genuine model evaluation, output dimension validation,
    and transparent failure handling without fabricating predictions.
    """

    @staticmethod
    def get_active_model():
        """
        Retrieves the active SOUND_CLASSIFICATION model version if and only if:
        1. task_type == SOUND_CLASSIFICATION  (guards against disease model selection)
        2. It is marked ACTIVE in the database
        3. Its artifact physically exists on disk
        4. It defines non-empty verified_classes

        task_type filtering is mandatory: without it, DB ordering by -created_at could
        cause a DISEASE_CLASSIFICATION model to be returned here when both models share
        ACTIVE status (ISSUE-3 fix, 2026-11-20).
        """
        active_models = ModelVersion.objects.filter(
            status=ModelStatus.ACTIVE,
            task_type=ModelTaskType.SOUND_CLASSIFICATION,
        )
        for model in active_models:
            if model.is_artifact_available() and model.verified_classes:
                return model
        return None

    @classmethod
    def validate_model_output(cls, raw_output, verified_classes):
        """
        Validates output shape and extracts normalized probability map.
        """
        if raw_output is None or len(raw_output) == 0:
            raise ValueError("Model produced empty output.")

        output_probs = raw_output[0].tolist() if hasattr(raw_output[0], 'tolist') else list(raw_output[0])

        if len(output_probs) != len(verified_classes):
            raise ValueError(
                f"Model output dimension ({len(output_probs)}) does not match "
                f"verified class label count ({len(verified_classes)})."
            )

        # Check for NaN / Inf
        if any(np.isnan(p) or np.isinf(p) for p in output_probs):
            raise ValueError("Model output contains NaN or infinite values.")

        # Build probability map rounded to 4 decimals
        prob_map = {
            cls_name: round(float(prob), 4)
            for cls_name, prob in zip(verified_classes, output_probs)
        }
        predicted_class = max(prob_map, key=prob_map.get)

        return predicted_class, prob_map

    @classmethod
    def execute_prediction(cls, recording, request_user=None):
        """
        Executes prediction on an authorized recording.
        If real model artifact is missing, records UNAVAILABLE state and raises ServiceUnavailable.
        """
        active_model = cls.get_active_model()

        if not active_model:
            # Transparently record that prediction could not be run because no CNN is deployed
            unavailable_prediction = Prediction.objects.create(
                recording=recording,
                model_version=None,
                prediction_status=PredictionStatus.UNAVAILABLE,
                error_details=(
                    "Inference unavailable: No verified CNN model artifact is currently deployed or active. "
                    "The system does not return fabricated predictions."
                )
            )
            raise ServiceUnavailable(
                detail={
                    "error": "ML Inference Service Unavailable",
                    "code": "MODEL_NOT_DEPLOYED",
                    "prediction_id": str(unavailable_prediction.id),
                    "recording_id": str(recording.id),
                    "message": (
                        "No trained convolutional neural network model artifact is currently available in "
                        "the model registry. To perform real-time classification, a trained CNN artifact "
                        "and verified label configuration must be registered and placed in ml/models/."
                    )
                }
            )

        # A real active model is registered: verify audio file exists
        if not recording.audio_file or not os.path.exists(recording.audio_file.path):
            prediction = Prediction.objects.create(
                recording=recording,
                model_version=active_model,
                prediction_status=PredictionStatus.FAILED,
                error_details="Recording audio file is missing or unreadable on server storage."
            )
            raise APIException("The physical audio file could not be accessed for inference.")

        start_time = time.perf_counter()

        try:
            # 1. Retrieve or load model from reusable cache
            loaded_model = ModelCache.get_model(active_model)
            if loaded_model is None:
                raise FileNotFoundError(
                    f"Model artifact not found at configured path: {active_model.artifact_path}"
                )

            # 2. Inspect expected model input shape if available
            expected_shape = getattr(loaded_model, 'input_shape', None)

            # 3. Preprocess full audio into overlapping sliding-window tensors
            input_batch = AudioPreprocessor.prepare_sliding_windows(
                audio_path=recording.audio_file.path,
                config=active_model.preprocessing_config,
                expected_shape=expected_shape
            )

            # 4. Forward inference pass across all windows
            raw_output = loaded_model.predict(input_batch, verbose=0)
            if len(raw_output) > 1:
                # Abnormality-aware pooling: mean Normal vs max abnormal class evidence
                probs_arr = np.asarray(raw_output, dtype=np.float64)
                agg = np.max(probs_arr, axis=0)
                agg[0] = float(np.mean(probs_arr[:, 0]))
                total_p = float(np.sum(agg))
                if total_p > 0:
                    agg = agg / total_p
                raw_output = np.expand_dims(agg, axis=0)

            # 5. Validate output dimensions against verified class labels
            verified_classes = active_model.verified_classes
            predicted_class, prob_map = cls.validate_model_output(raw_output, verified_classes)

            duration_ms = int((time.perf_counter() - start_time) * 1000)

            # 6. Persist successful prediction
            prediction = Prediction.objects.create(
                recording=recording,
                model_version=active_model,
                predicted_class=predicted_class,
                probability_scores=prob_map,
                prediction_status=PredictionStatus.SUCCESS,
                inference_duration_ms=duration_ms
            )
            return prediction

        except Exception as exc:
            duration_ms = int((time.perf_counter() - start_time) * 1000)
            logger.exception("Inference execution failed: %s", exc)
            prediction = Prediction.objects.create(
                recording=recording,
                model_version=active_model,
                prediction_status=PredictionStatus.FAILED,
                error_details=f"Inference error: {str(exc)}",
                inference_duration_ms=duration_ms
            )
            raise APIException(f"Model inference failed: {str(exc)}")
