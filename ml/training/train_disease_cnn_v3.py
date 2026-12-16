#!/usr/bin/env python3
"""
Improved Disease Screening CNN Training Pipeline (v3).

Fixes the BatchNormalization train/eval collapse in v1/v2 by using:
  - LayerNormalization across all convolutional blocks
  - Dual Pooling (GlobalAveragePooling2D + GlobalMaxPooling2D)
  - Balanced oversampling + SpecAugment on training folds only
  - Balanced Accuracy + Macro F1 checkpoint selection (anti-collapse)
"""

import os
import sys
import csv
import json
import logging
from pathlib import Path
from collections import Counter

import numpy as np

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("MPLCONFIGDIR", "/tmp")

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("DiseaseCNNTrainerV3")

DISEASE_CLASSES = ["Healthy Control", "Pneumonia", "Wheezing Disorders"]
MANIFEST_PATH = PROJECT_ROOT / "ml" / "features" / "extracted" / "disease_split_manifest.csv"
SAVED_MODELS_DIR = PROJECT_ROOT / "ml" / "models" / "saved_models"
REPORTS_DIR = PROJECT_ROOT / "ml" / "evaluation" / "reports"


def load_disease_splits(val_fold: int = 0):
    X_tr, y_tr, pids_tr = [], [], []
    X_val, y_val, pids_val = [], [], []

    with open(MANIFEST_PATH, "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            fpath = PROJECT_ROOT / row["feature_path"]
            if not fpath.exists():
                continue
            arr = np.load(fpath)["tensor"][0].astype(np.float32)  # (128, 128, 1)
            label = int(row["disease_class_index"])
            pid = row["patient_id"]
            if int(row["cv_fold"]) == val_fold:
                X_val.append(arr)
                y_val.append(label)
                pids_val.append(pid)
            else:
                X_tr.append(arr)
                y_tr.append(label)
                pids_tr.append(pid)

    assert len(set(pids_tr).intersection(set(pids_val))) == 0, "Patient leakage detected!"
    return (
        np.array(X_tr, dtype=np.float32),
        np.array(y_tr, dtype=np.int32),
        np.array(X_val, dtype=np.float32),
        np.array(y_val, dtype=np.int32),
        pids_val,
    )


def spec_augment_batch(X_batch: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    out = X_batch.copy()
    bs, n_mels, n_frames, _ = out.shape
    for i in range(bs):
        scale = rng.uniform(0.92, 1.08)
        shift = rng.uniform(-0.03, 0.03)
        out[i] = np.clip(out[i] * scale + shift, 0.0, 1.0)
        if rng.random() < 0.65:
            f_w = int(rng.integers(4, 16))
            f0 = int(rng.integers(0, max(1, n_mels - f_w)))
            out[i, f0:f0 + f_w, :, 0] = 0.0
        if rng.random() < 0.65:
            t_w = int(rng.integers(6, 20))
            t0 = int(rng.integers(0, max(1, n_frames - t_w)))
            out[i, :, t0:t0 + t_w, 0] = 0.0
    return out


def build_balanced_pool(X_tr, y_tr, seed=42):
    rng = np.random.default_rng(seed)
    idx_by_cls = {c: np.where(y_tr == c)[0] for c in range(3)}
    # Balance toward ~500 samples per class so Pneumonia prior doesn't overwhelm Healthy/Wheezing
    targets = {0: 450, 1: 600, 2: 500}
    X_parts, y_parts = [], []
    for c, tgt in targets.items():
        orig = idx_by_cls[c]
        if len(orig) >= tgt:
            pick = rng.choice(orig, size=tgt, replace=False)
        else:
            pick = np.concatenate([orig, rng.choice(orig, size=tgt - len(orig), replace=True)])
        X_parts.append(X_tr[pick])
        y_parts.append(np.full(len(pick), c, dtype=np.int32))
    X_bal = np.concatenate(X_parts, axis=0)
    y_bal = np.concatenate(y_parts, axis=0)
    perm = rng.permutation(len(y_bal))
    return X_bal[perm], y_bal[perm]


def build_disease_cnn_v3(input_shape=(128, 128, 1), num_classes=3, learning_rate=5e-4):
    import tensorflow as tf
    from tensorflow.keras import layers, models, regularizers

    inputs = layers.Input(shape=input_shape, name="mel_spectrogram_input")

    x = layers.Conv2D(24, (3, 3), padding="same", kernel_regularizer=regularizers.l2(2e-4), name="conv_b1")(inputs)
    x = layers.ReLU(name="relu_b1")(x)
    x = layers.LayerNormalization(name="ln_b1")(x)
    x = layers.MaxPooling2D((2, 2), name="pool_b1")(x)
    x = layers.Dropout(0.20, name="drop_b1")(x)

    x = layers.Conv2D(48, (3, 3), padding="same", kernel_regularizer=regularizers.l2(2e-4), name="conv_b2")(x)
    x = layers.ReLU(name="relu_b2")(x)
    x = layers.LayerNormalization(name="ln_b2")(x)
    x = layers.MaxPooling2D((2, 2), name="pool_b2")(x)
    x = layers.Dropout(0.25, name="drop_b2")(x)

    x = layers.Conv2D(96, (3, 3), padding="same", kernel_regularizer=regularizers.l2(2e-4), name="last_conv_layer")(x)
    x = layers.ReLU(name="relu_b3")(x)
    x = layers.LayerNormalization(name="ln_b3")(x)

    gap = layers.GlobalAveragePooling2D(name="gap")(x)
    gmp = layers.GlobalMaxPooling2D(name="gmp")(x)
    x = layers.Concatenate(name="dual_pool")([gap, gmp])
    x = layers.Dropout(0.35, name="drop_pool")(x)

    x = layers.Dense(64, activation="relu", kernel_regularizer=regularizers.l2(2e-4), name="dense1")(x)
    x = layers.Dropout(0.35, name="drop_dense")(x)
    outputs = layers.Dense(num_classes, activation="softmax", name="disease_output")(x)

    model = models.Model(inputs=inputs, outputs=outputs, name="disease_cnn_v3")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss=tf.keras.losses.CategoricalCrossentropy(label_smoothing=0.05),
        metrics=["accuracy"],
    )
    return model


def compute_metrics(y_true, y_pred, num_classes=3):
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
        per_class[DISEASE_CLASSES[c]] = {
            "precision": round(float(prec), 4),
            "recall": round(float(rec), 4),
            "f1": round(float(f1), 4),
            "support": sup,
        }
    return {
        "accuracy": round(float(np.mean(y_true == y_pred)), 4),
        "balanced_accuracy": round(float(np.mean(recalls)), 4),
        "macro_f1": round(float(np.mean(f1s)), 4),
        "confusion_matrix": cm.tolist(),
        "per_class": per_class,
    }


def main():
    import tensorflow as tf
    tf.keras.utils.set_random_seed(42)

    X_tr, y_tr, X_val, y_val, pids_val = load_disease_splits(val_fold=0)
    logger.info("Disease Train: %d (%s) | Val: %d (%s)",
                len(y_tr), Counter(y_tr.tolist()), len(y_val), Counter(y_val.tolist()))

    X_bal, y_bal = build_balanced_pool(X_tr, y_tr, seed=42)
    y_bal_oh = tf.keras.utils.to_categorical(y_bal, num_classes=3)

    model = build_disease_cnn_v3(input_shape=(128, 128, 1), num_classes=3, learning_rate=5e-4)
    SAVED_MODELS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    best_path = SAVED_MODELS_DIR / "sprsound-disease-cnn-v3.keras"

    best_score = -1.0
    best_epoch = -1
    patience = 0
    rng = np.random.default_rng(77)

    for epoch in range(1, 19):
        X_ep = spec_augment_batch(X_bal, rng)
        perm = rng.permutation(len(y_bal_oh))
        hist = model.fit(X_ep[perm], y_bal_oh[perm], batch_size=32, epochs=1, verbose=0)
        val_probs = model.predict(X_val, batch_size=64, verbose=0)
        val_preds = np.argmax(val_probs, axis=1)
        val_m = compute_metrics(y_val, val_preds)

        n_pred = len(set(val_preds.tolist()))
        score = 0.6 * val_m["balanced_accuracy"] + 0.4 * val_m["macro_f1"]
        if n_pred < 2:
            score *= 0.2

        logger.info(
            "Epoch %02d/18 | loss=%.4f acc=%.3f | val_acc=%.3f bal_acc=%.3f macro_f1=%.3f | recalls: HC=%.2f Pn=%.2f Wh=%.2f",
            epoch, float(hist.history["loss"][0]), float(hist.history["accuracy"][0]),
            val_m["accuracy"], val_m["balanced_accuracy"], val_m["macro_f1"],
            val_m["per_class"]["Healthy Control"]["recall"],
            val_m["per_class"]["Pneumonia"]["recall"],
            val_m["per_class"]["Wheezing Disorders"]["recall"],
        )

        if score > best_score:
            best_score = score
            best_epoch = epoch
            patience = 0
            model.save(best_path)
        else:
            patience += 1
            if patience == 4:
                old_lr = float(model.optimizer.learning_rate.numpy())
                model.optimizer.learning_rate.assign(max(old_lr * 0.5, 5e-5))
            if patience >= 8:
                break

    best_model = tf.keras.models.load_model(best_path, compile=False)
    val_probs = best_model.predict(X_val, batch_size=64, verbose=0)
    val_preds = np.argmax(val_probs, axis=1)
    val_m = compute_metrics(y_val, val_preds)

    # Patient-level soft-probability pooling across each patient's sites
    by_pid = {}
    for pid, yt, probs in zip(pids_val, y_val, val_probs):
        by_pid.setdefault(pid, {"y": int(yt), "probs": []})["probs"].append(probs)
    p_true, p_pred = [], []
    for pid, info in by_pid.items():
        mean_p = np.mean(info["probs"], axis=0)
        p_true.append(info["y"])
        p_pred.append(int(np.argmax(mean_p)))
    pat_m = compute_metrics(np.array(p_true), np.array(p_pred))

    report = {
        "model_version": "sprsound-disease-cnn-v3",
        "best_epoch": best_epoch,
        "recording_level_val_fold0": val_m,
        "patient_level_pooled_val_fold0": {"patients": len(by_pid), **pat_m},
    }
    with open(REPORTS_DIR / "sprsound_disease_cnn_v3_eval.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    logger.info("Best epoch %d | Recording bal_acc=%.4f macro_f1=%.4f | Patient-pooled (%d) acc=%.4f bal_acc=%.4f macro_f1=%.4f",
                best_epoch, val_m["balanced_accuracy"], val_m["macro_f1"],
                len(by_pid), pat_m["accuracy"], pat_m["balanced_accuracy"], pat_m["macro_f1"])


if __name__ == "__main__":
    main()
