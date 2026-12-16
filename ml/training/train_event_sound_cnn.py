#!/usr/bin/env python3
"""
Continuous-Window Respiratory Sound CNN Training & Sliding-Window Evaluation.

Extracts 2.56s (128x40) continuous Mel-spectrogram windows centered on each
annotated breath event WITHOUT artificial zero-padding, ensuring 100% consistency
between training windows and full-recording sliding-window inference.
"""

import os
import sys
import csv
import json
import logging
import argparse
from pathlib import Path
from collections import Counter

import numpy as np

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("MPLCONFIGDIR", "/tmp")

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("ContinuousEventCNNTrainer")

CLASSES = ["Normal", "CAS", "DAS", "CAS & DAS"]
EVENT_TO_4CLASS = {
    "Normal": 0,
    "Wheeze": 1,
    "Rhonchi": 1,
    "Stridor": 1,
    "Fine Crackle": 2,
    "Coarse Crackle": 2,
    "Wheeze+Crackle": 3,
}

EXTRACTED_DIR = PROJECT_ROOT / "ml" / "features" / "extracted"
SAVED_MODELS_DIR = PROJECT_ROOT / "ml" / "models" / "saved_models"
REPORTS_DIR = PROJECT_ROOT / "ml" / "evaluation" / "reports"
CACHE_PATH = EXTRACTED_DIR / "continuous_event_windows_cache.npz"

WIN_W = 40
STRIDE = 16


def build_wav_index():
    return {
        p.stem: p
        for p in (PROJECT_ROOT / "ml" / "dataset" / "SPRSound").rglob("*.wav")
    }


def extract_continuous_window(mel_2d: np.ndarray, mid_ms: float, sr: int = 8000, hop_length: int = 512, win_w: int = WIN_W) -> np.ndarray:
    """Extracts a continuous (128, win_w, 1) slice centered at mid_ms from full-recording mel_2d."""
    total_t = mel_2d.shape[1]
    if total_t <= win_w:
        pad_w = win_w - total_t
        pad_l = pad_w // 2
        pad_r = pad_w - pad_l
        sl = np.pad(mel_2d, ((0, 0), (pad_l, pad_r)), mode="constant")
        return sl[..., np.newaxis].astype(np.float32)

    mid_frame = int(round((mid_ms / 1000.0) * sr / hop_length))
    start = max(0, min(total_t - win_w, mid_frame - win_w // 2))
    sl = mel_2d[:, start:start + win_w]
    return sl[..., np.newaxis].astype(np.float32)


def load_or_build_continuous_events(val_fold: int = 0, rebuild: bool = False):
    if CACHE_PATH.exists() and not rebuild:
        logger.info("Loading cached continuous event windows from %s", CACHE_PATH)
        d = np.load(CACHE_PATH)
        return d["X_train"], d["y_train"], d["X_val"], d["y_val"], d["X_test"], d["y_test"]

    from ml.preprocessing.respiratory_preprocessor import RespiratoryAudioPreprocessor, PreprocessingConfig
    pre = RespiratoryAudioPreprocessor(PreprocessingConfig())
    wav_index = build_wav_index()

    mel_cache = {}

    def get_mel(record_id: str) -> np.ndarray:
        if record_id not in mel_cache:
            audio, sr = pre.load_audio(str(wav_index[record_id]))
            mel_cache[record_id] = pre.compute_mel_spectrogram(audio, sr=sr)
        return mel_cache[record_id]

    X_train, y_train, X_val, y_val = [], [], [], []
    with open(EXTRACTED_DIR / "train_event_manifest.csv", "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            ev = row["event_type"]
            if ev not in EVENT_TO_4CLASS:
                continue
            mel = get_mel(row["record_id"])
            mid_ms = 0.5 * (float(row["start_ms"]) + float(row["end_ms"]))
            win = extract_continuous_window(mel, mid_ms)
            if int(row["cv_fold"]) == val_fold:
                X_val.append(win)
                y_val.append(EVENT_TO_4CLASS[ev])
            else:
                X_train.append(win)
                y_train.append(EVENT_TO_4CLASS[ev])

    X_test, y_test = [], []
    with open(EXTRACTED_DIR / "inter_2022_event_manifest.csv", "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            ev = row["event_type"]
            if ev not in EVENT_TO_4CLASS:
                continue
            mel = get_mel(row["record_id"])
            mid_ms = 0.5 * (float(row["start_ms"]) + float(row["end_ms"]))
            win = extract_continuous_window(mel, mid_ms)
            X_test.append(win)
            y_test.append(EVENT_TO_4CLASS[ev])

    X_train = np.array(X_train, dtype=np.float32)
    y_train = np.array(y_train, dtype=np.int32)
    X_val = np.array(X_val, dtype=np.float32)
    y_val = np.array(y_val, dtype=np.int32)
    X_test = np.array(X_test, dtype=np.float32)
    y_test = np.array(y_test, dtype=np.int32)

    np.savez_compressed(
        CACHE_PATH,
        X_train=X_train, y_train=y_train,
        X_val=X_val, y_val=y_val,
        X_test=X_test, y_test=y_test,
    )
    logger.info("Saved continuous event cache (%d train, %d val, %d test) to %s",
                len(y_train), len(y_val), len(y_test), CACHE_PATH)
    return X_train, y_train, X_val, y_val, X_test, y_test


def spec_augment_batch(X_batch: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    out = X_batch.copy()
    batch_size, n_mels, n_frames, _ = out.shape
    for i in range(batch_size):
        scale = rng.uniform(0.9, 1.1)
        shift = rng.uniform(-0.04, 0.04)
        out[i] = np.clip(out[i] * scale + shift, 0.0, 1.0)
        if rng.random() < 0.65:
            f_w = int(rng.integers(4, 16))
            f0 = int(rng.integers(0, max(1, n_mels - f_w)))
            out[i, f0:f0 + f_w, :, 0] = 0.0
        if rng.random() < 0.65:
            t_w = int(rng.integers(2, 8))
            t0 = int(rng.integers(0, max(1, n_frames - t_w)))
            out[i, :, t0:t0 + t_w, 0] = 0.0
        if rng.random() < 0.5:
            shift_t = int(rng.integers(-5, 6))
            if shift_t != 0:
                out[i, :, :, 0] = np.roll(out[i, :, :, 0], shift_t, axis=1)
    return out


def build_balanced_training_set(X_train, y_train, seed=42):
    rng = np.random.default_rng(seed)
    idx_by_cls = {c: np.where(y_train == c)[0] for c in range(4)}

    X_parts, y_parts = [], []

    # 0: Normal
    sel_0 = rng.choice(idx_by_cls[0], size=min(1800, len(idx_by_cls[0])), replace=False)
    X_parts.append(X_train[sel_0])
    y_parts.append(np.zeros(len(sel_0), dtype=np.int32))

    # 1: CAS, 2: DAS
    for cls_id, target_n in [(1, 1200), (2, 1200)]:
        orig_idx = idx_by_cls[cls_id]
        X_parts.append(X_train[orig_idx])
        y_parts.append(np.full(len(orig_idx), cls_id, dtype=np.int32))
        extra_n = max(0, target_n - len(orig_idx))
        if extra_n > 0:
            pick = rng.choice(orig_idx, size=extra_n, replace=True)
            X_parts.append(X_train[pick])
            y_parts.append(np.full(extra_n, cls_id, dtype=np.int32))

    # 3: CAS & DAS (real + synthetic superposition)
    orig_3 = idx_by_cls[3]
    X_parts.append(X_train[orig_3])
    y_parts.append(np.full(len(orig_3), 3, dtype=np.int32))
    pick_3 = rng.choice(orig_3, size=100, replace=True)
    X_parts.append(X_train[pick_3])
    y_parts.append(np.full(100, 3, dtype=np.int32))

    synth_n = 350
    pick_cas = rng.choice(idx_by_cls[1], size=synth_n, replace=True)
    pick_das = rng.choice(idx_by_cls[2], size=synth_n, replace=True)
    alpha = rng.uniform(0.85, 1.0, size=(synth_n, 1, 1, 1)).astype(np.float32)
    beta = rng.uniform(0.85, 1.0, size=(synth_n, 1, 1, 1)).astype(np.float32)
    X_synth = np.maximum(X_train[pick_cas] * alpha, X_train[pick_das] * beta)
    X_parts.append(X_synth.astype(np.float32))
    y_parts.append(np.full(synth_n, 3, dtype=np.int32))

    X_bal = np.concatenate(X_parts, axis=0)
    y_bal = np.concatenate(y_parts, axis=0)
    perm = rng.permutation(len(y_bal))
    return X_bal[perm], y_bal[perm]


def build_event_cnn(input_shape=(128, 40, 1), num_classes=4, learning_rate=8e-4):
    import tensorflow as tf
    from tensorflow.keras import layers, models, regularizers

    inputs = layers.Input(shape=input_shape, name="mel_spectrogram_input")

    x = layers.Conv2D(32, (3, 3), padding="same", kernel_regularizer=regularizers.l2(1e-4), name="conv2d_block1")(inputs)
    x = layers.ReLU(name="relu_block1")(x)
    x = layers.LayerNormalization(name="ln_block1")(x)
    x = layers.MaxPooling2D((2, 2), name="pool_block1")(x)
    x = layers.Dropout(0.15, name="dropout_block1")(x)

    x = layers.Conv2D(64, (3, 3), padding="same", kernel_regularizer=regularizers.l2(1e-4), name="conv2d_block2")(x)
    x = layers.ReLU(name="relu_block2")(x)
    x = layers.LayerNormalization(name="ln_block2")(x)
    x = layers.MaxPooling2D((2, 2), name="pool_block2")(x)
    x = layers.Dropout(0.20, name="dropout_block2")(x)

    x = layers.Conv2D(128, (3, 3), padding="same", kernel_regularizer=regularizers.l2(1e-4), name="conv2d_block3")(x)
    x = layers.ReLU(name="relu_block3")(x)
    x = layers.LayerNormalization(name="ln_block3")(x)
    x = layers.MaxPooling2D((2, 2), name="pool_block3")(x)
    x = layers.Dropout(0.25, name="dropout_block3")(x)

    x = layers.Conv2D(192, (3, 3), padding="same", kernel_regularizer=regularizers.l2(1e-4), name="last_conv_layer")(x)
    x = layers.ReLU(name="relu_block4")(x)
    x = layers.LayerNormalization(name="ln_block4")(x)

    gap = layers.GlobalAveragePooling2D(name="global_avg_pool")(x)
    gmp = layers.GlobalMaxPooling2D(name="global_max_pool")(x)
    x = layers.Concatenate(name="dual_pool_concat")([gap, gmp])
    x = layers.Dropout(0.35, name="dropout_dual_pool")(x)

    x = layers.Dense(128, activation="relu", kernel_regularizer=regularizers.l2(1e-4), name="dense_features")(x)
    x = layers.Dropout(0.35, name="dropout_dense")(x)
    outputs = layers.Dense(num_classes, activation="softmax", name="output_probabilities")(x)

    model = models.Model(inputs=inputs, outputs=outputs, name="PediatricContinuousSoundCNN")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss=tf.keras.losses.CategoricalCrossentropy(label_smoothing=0.05),
        metrics=["accuracy"],
    )
    return model


def compute_metrics(y_true, y_pred, num_classes=4):
    cm = np.zeros((num_classes, num_classes), dtype=int)
    for t, p in zip(y_true, y_pred):
        cm[int(t), int(p)] += 1
    recalls, f1s = [], []
    per_class = {}
    for c in range(num_classes):
        tp = int(cm[c, c])
        fp = int(cm[:, c].sum() - tp)
        sup = int(cm[c, :].sum())
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / sup if sup > 0 else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        recalls.append(rec)
        f1s.append(f1)
        per_class[CLASSES[c]] = {
            "precision": round(float(prec), 4),
            "recall": round(float(rec), 4),
            "f1": round(float(f1), 4),
            "support": sup,
        }
    return {
        "accuracy": round(float(np.mean(y_true == y_pred)), 4) if len(y_true) else 0.0,
        "balanced_accuracy": round(float(np.mean(recalls)), 4),
        "macro_f1": round(float(np.mean(f1s)), 4),
        "confusion_matrix": cm.tolist(),
        "per_class": per_class,
    }


def extract_sliding_windows(mel_spec_2d: np.ndarray, win_w: int = WIN_W, stride: int = STRIDE) -> np.ndarray:
    n_mels, total_t = mel_spec_2d.shape
    if total_t <= win_w:
        pad_w = win_w - total_t
        pad_l = pad_w // 2
        pad_r = pad_w - pad_l
        padded = np.pad(mel_spec_2d, ((0, 0), (pad_l, pad_r)), mode="constant")
        return padded[np.newaxis, :, :, np.newaxis].astype(np.float32)

    starts = list(range(0, total_t - win_w + 1, stride))
    if starts[-1] != total_t - win_w:
        starts.append(total_t - win_w)
    windows = [mel_spec_2d[:, s:s + win_w] for s in starts]
    return np.stack(windows, axis=0)[..., np.newaxis].astype(np.float32)


def aggregate_window_probs(probs: np.ndarray) -> np.ndarray:
    """
    Recording-level aggregation across overlapping 2.56s windows:
      - Normal: mean Normal probability across windows (or 1 - max_abnormal)
      - CAS: top-2 mean of CAS window probabilities
      - DAS: top-2 mean of DAS window probabilities
      - CAS & DAS: max(max CAS&DAS, min(top2_CAS, top2_DAS))
    """
    k = min(2, len(probs))
    mean_norm = float(np.mean(probs[:, 0]))
    top_cas = float(np.mean(np.sort(probs[:, 1])[-k:]))
    top_das = float(np.mean(np.sort(probs[:, 2])[-k:]))
    max_both = float(np.max(probs[:, 3]))
    score_both = max(max_both, min(top_cas, top_das))

    raw = np.array([mean_norm, top_cas, top_das, score_both], dtype=np.float64)
    total = float(np.sum(raw))
    return raw / total if total > 0 else raw


def evaluate_record_split(model, manifest_path: Path, fold_filter=None):
    from ml.preprocessing.respiratory_preprocessor import RespiratoryAudioPreprocessor, PreprocessingConfig

    pre = RespiratoryAudioPreprocessor(PreprocessingConfig())
    wav_index = build_wav_index()
    cls_to_idx = {c: i for i, c in enumerate(CLASSES)}
    y_true, y_pred = [], []

    rows = []
    with open(manifest_path, "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row.get("is_poor_quality", "").lower() == "true":
                continue
            if fold_filter is not None and int(row["cv_fold"]) != fold_filter:
                continue
            if row["record_annotation"] not in cls_to_idx:
                continue
            rows.append(row)

    for row in rows:
        audio, sr = pre.load_audio(str(wav_index[row["record_id"]]))
        mel = pre.compute_mel_spectrogram(audio, sr=sr)
        windows = extract_sliding_windows(mel, win_w=WIN_W, stride=STRIDE)
        probs = model.predict(windows, verbose=0)
        agg = aggregate_window_probs(probs)
        y_true.append(cls_to_idx[row["record_annotation"]])
        y_pred.append(int(np.argmax(agg)))

    return compute_metrics(np.array(y_true), np.array(y_pred)), len(rows)


def main():
    import tensorflow as tf

    parser = argparse.ArgumentParser()
    parser.add_argument("--rebuild-cache", action="store_true")
    parser.add_argument("--epochs", type=int, default=18)
    args = parser.parse_args()

    tf.keras.utils.set_random_seed(42)
    X_train, y_train, X_val, y_val, X_test, y_test = load_or_build_continuous_events(
        val_fold=0, rebuild=args.rebuild_cache
    )
    logger.info("Continuous Events — Train: %d, Val: %d, Test: %d", len(y_train), len(y_val), len(y_test))

    X_bal, y_bal = build_balanced_training_set(X_train, y_train, seed=42)
    y_bal_oh = tf.keras.utils.to_categorical(y_bal, num_classes=4)
    logger.info("Balanced pool: %d -> %s", len(y_bal), Counter(y_bal.tolist()))

    model = build_event_cnn(input_shape=(128, WIN_W, 1), num_classes=4, learning_rate=8e-4)

    SAVED_MODELS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    best_model_path = SAVED_MODELS_DIR / "sprsound-sound-event-cnn-v2.keras"

    best_score = -1.0
    best_epoch = -1
    patience_counter = 0
    history_log = []
    rng = np.random.default_rng(123)

    for epoch in range(1, args.epochs + 1):
        X_ep = spec_augment_batch(X_bal, rng)
        perm = rng.permutation(len(y_bal_oh))
        hist = model.fit(X_ep[perm], y_bal_oh[perm], batch_size=64, epochs=1, verbose=0)
        train_loss = float(hist.history["loss"][0])
        train_acc = float(hist.history["accuracy"][0])

        val_probs = model.predict(X_val, batch_size=128, verbose=0)
        val_preds = np.argmax(val_probs, axis=1)
        val_m = compute_metrics(y_val, val_preds)

        n_pred_classes = len(set(val_preds.tolist()))
        score = 0.6 * val_m["balanced_accuracy"] + 0.4 * val_m["macro_f1"]
        if n_pred_classes < 3:
            score *= 0.25

        history_log.append({
            "epoch": epoch,
            "train_loss": round(train_loss, 4),
            "train_acc": round(train_acc, 4),
            "val_acc": val_m["accuracy"],
            "val_bal_acc": val_m["balanced_accuracy"],
            "val_macro_f1": val_m["macro_f1"],
            "val_per_class_recall": {k: v["recall"] for k, v in val_m["per_class"].items()},
        })

        logger.info(
            "Epoch %02d/%02d | loss=%.4f acc=%.3f | val_acc=%.3f bal_acc=%.3f macro_f1=%.3f | recalls: N=%.2f CAS=%.2f DAS=%.2f Both=%.2f",
            epoch, args.epochs, train_loss, train_acc,
            val_m["accuracy"], val_m["balanced_accuracy"], val_m["macro_f1"],
            val_m["per_class"]["Normal"]["recall"],
            val_m["per_class"]["CAS"]["recall"],
            val_m["per_class"]["DAS"]["recall"],
            val_m["per_class"]["CAS & DAS"]["recall"],
        )

        if score > best_score:
            best_score = score
            best_epoch = epoch
            patience_counter = 0
            model.save(best_model_path)
        else:
            patience_counter += 1
            if patience_counter == 4:
                old_lr = float(model.optimizer.learning_rate.numpy())
                model.optimizer.learning_rate.assign(max(old_lr * 0.5, 5e-5))
                logger.info("Reduced LR to %.6f", float(model.optimizer.learning_rate.numpy()))
            if patience_counter >= 9:
                logger.info("Early stopping at epoch %d (best epoch=%d)", epoch, best_epoch)
                break

    best_model = tf.keras.models.load_model(best_model_path, compile=False)

    val_ev_metrics = compute_metrics(y_val, np.argmax(best_model.predict(X_val, batch_size=128, verbose=0), axis=1))
    test_ev_metrics = compute_metrics(y_test, np.argmax(best_model.predict(X_test, batch_size=128, verbose=0), axis=1))

    val_rec_metrics, val_rec_n = evaluate_record_split(
        best_model, EXTRACTED_DIR / "train_record_manifest.csv", fold_filter=0
    )
    test_rec_metrics, test_rec_n = evaluate_record_split(
        best_model, EXTRACTED_DIR / "inter_2022_record_manifest.csv", fold_filter=None
    )

    report = {
        "model_version": "sprsound-sound-event-cnn-v2",
        "best_epoch": best_epoch,
        "input_shape": [None, 128, WIN_W, 1],
        "classes": CLASSES,
        "event_level_val_fold0": val_ev_metrics,
        "event_level_held_out_test": test_ev_metrics,
        "record_level_sliding_window_val_fold0": {"samples": val_rec_n, **val_rec_metrics},
        "record_level_sliding_window_held_out_test": {"samples": test_rec_n, **test_rec_metrics},
        "history": history_log,
    }
    with open(REPORTS_DIR / "sprsound_sound_event_cnn_v2_eval.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    logger.info("=== FINAL EVALUATION SUMMARY (best epoch %d) ===", best_epoch)
    logger.info("Event Val Fold 0:  acc=%.4f bal_acc=%.4f macro_f1=%.4f",
                val_ev_metrics["accuracy"], val_ev_metrics["balanced_accuracy"], val_ev_metrics["macro_f1"])
    logger.info("Event Held-Out:    acc=%.4f bal_acc=%.4f macro_f1=%.4f | per_class=%s",
                test_ev_metrics["accuracy"], test_ev_metrics["balanced_accuracy"], test_ev_metrics["macro_f1"],
                test_ev_metrics["per_class"])
    logger.info("Record Sliding Val Fold 0 (%d): acc=%.4f bal_acc=%.4f macro_f1=%.4f | per_class=%s",
                val_rec_n, val_rec_metrics["accuracy"], val_rec_metrics["balanced_accuracy"],
                val_rec_metrics["macro_f1"], val_rec_metrics["per_class"])
    logger.info("Record Sliding Held-Out (%d):   acc=%.4f bal_acc=%.4f macro_f1=%.4f | per_class=%s",
                test_rec_n, test_rec_metrics["accuracy"], test_rec_metrics["balanced_accuracy"],
                test_rec_metrics["macro_f1"], test_rec_metrics["per_class"])


if __name__ == "__main__":
    main()
