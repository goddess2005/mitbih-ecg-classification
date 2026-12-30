"""End-to-end MIT-BIH beat classification experiment."""

from __future__ import annotations

import csv
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence, Tuple

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import wfdb
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score

from .config import load_config, record_name
from .data import all_records
from .processing import (
    BEAT_SYMBOLS,
    detection_metrics,
    extract_beat_features,
    feature_names,
    normalize_annotation_symbols,
    pan_tompkins,
    preprocess_ecg,
)


@dataclass
class RecordResult:
    """Features, labels, metrics, and display data from one ECG record."""

    record: str
    features: np.ndarray
    labels: np.ndarray
    detection: Dict[str, Any]
    example: Dict[str, Any]


def safe_divide(numerator: float, denominator: float) -> float:
    return float(numerator / denominator) if denominator else 0.0


def binary_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    scores: np.ndarray | None = None,
) -> Dict[str, Any]:
    """Calculate imbalance-aware binary classification metrics."""
    y_true = np.asarray(y_true, dtype=int).reshape(-1)
    y_pred = np.asarray(y_pred, dtype=int).reshape(-1)
    if y_true.size != y_pred.size or y_true.size == 0:
        raise ValueError("Metric inputs must be non-empty and have equal length")

    cm = np.zeros((2, 2), dtype=int)
    for truth, prediction in zip(y_true, y_pred):
        cm[int(truth), int(prediction)] += 1

    precision = np.zeros(2, dtype=float)
    recall = np.zeros(2, dtype=float)
    f1 = np.zeros(2, dtype=float)
    for cls in (0, 1):
        tp = float(cm[cls, cls])
        fp = float(cm[:, cls].sum() - tp)
        fn = float(cm[cls, :].sum() - tp)
        precision[cls] = safe_divide(tp, tp + fp)
        recall[cls] = safe_divide(tp, tp + fn)
        f1[cls] = safe_divide(2.0 * tp, 2.0 * tp + fp + fn)

    ap = float("nan")
    if scores is not None and np.unique(y_true).size == 2:
        ap = float(average_precision_score(y_true, scores))

    return {
        "accuracy": safe_divide(float(np.trace(cm)), float(cm.sum())),
        "balanced_accuracy": float(np.mean(recall)),
        "macro_precision": float(np.mean(precision)),
        "macro_recall": float(np.mean(recall)),
        "macro_f1": float(np.mean(f1)),
        "pr_auc": ap,
        "per_class": {
            "normal": {
                "precision": float(precision[0]),
                "recall": float(recall[0]),
                "f1": float(f1[0]),
                "support": int(cm[0, :].sum()),
            },
            "abnormal": {
                "precision": float(precision[1]),
                "recall": float(recall[1]),
                "f1": float(f1[1]),
                "support": int(cm[1, :].sum()),
            },
        },
        "confusion_matrix": {
            "tn": int(cm[0, 0]),
            "fp": int(cm[0, 1]),
            "fn": int(cm[1, 0]),
            "tp": int(cm[1, 1]),
            "array": cm.tolist(),
        },
    }


def process_one_record(record: int, config: Dict[str, Any]) -> RecordResult:
    """Load, filter, detect, match, and featurize one MIT-BIH record."""
    name = record_name(record)
    base = Path(config["paths"]["data_dir"]) / name
    wf_record = wfdb.rdrecord(str(base), physical=True)
    fs = float(wf_record.fs)
    expected_fs = float(config["dataset"]["sampling_frequency_hz"])
    if abs(fs - expected_fs) > 1e-9:
        raise ValueError(f"{name}: expected {expected_fs} Hz, found {fs} Hz")
    raw = np.asarray(wf_record.p_signal[:, 0], dtype=float).reshape(-1)
    if not np.all(np.isfinite(raw)):
        raise ValueError(f"{name}: signal contains non-finite samples")

    prep = config["preprocessing"]
    clean = preprocess_ecg(
        raw,
        fs,
        float(prep["lowcut_hz"]),
        float(prep["highcut_hz"]),
        int(prep["filter_order"]),
    )
    detector = pan_tompkins(raw, fs, config)

    annotation = wfdb.rdann(str(base), "atr")
    annotation_samples = np.asarray(annotation.sample, dtype=int).reshape(-1)
    annotation_symbols = normalize_annotation_symbols(annotation.symbol)
    beat_mask = np.array([symbol in BEAT_SYMBOLS for symbol in annotation_symbols], dtype=bool)
    reference_peaks = annotation_samples[beat_mask]
    reference_symbols = [
        symbol for symbol, keep in zip(annotation_symbols, beat_mask) if keep
    ]

    tolerance = int(
        round(float(config["pan_tompkins"]["match_tolerance_s"]) * fs)
    )
    detection = detection_metrics(detector.peaks, reference_peaks, tolerance)
    features, labels, _, _ = extract_beat_features(
        clean,
        detector.peaks,
        detection["detected_indices"],
        detection["reference_indices"],
        reference_symbols,
        fs,
        config,
    )

    public_detection = {
        key: value
        for key, value in detection.items()
        if key not in ("detected_indices", "reference_indices")
    }
    example = {
        "record": name,
        "fs": fs,
        "time": np.arange(raw.size, dtype=float) / fs,
        "raw": raw,
        "clean": clean,
        "detected": detector.peaks,
        "bandpassed": detector.bandpassed,
        "derivative": detector.derivative,
        "squared": detector.squared,
        "integrated": detector.integrated,
        "candidate_count": detector.candidate_count,
    }
    return RecordResult(name, features, labels, public_detection, example)


def _paper_axes(ax: Any) -> None:
    ax.grid(alpha=0.25, linewidth=0.7)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def save_waveform_figure(example: Dict[str, Any], path: Path) -> None:
    fs = float(example["fs"])
    n_plot = min(example["raw"].size, int(round(12.0 * fs)))
    time = example["time"][:n_plot]
    fig, axes = plt.subplots(2, 1, figsize=(10.5, 6.4), sharex=True)
    axes[0].plot(time, example["raw"][:n_plot], color="#64748b", linewidth=0.8)
    axes[0].set_ylabel("Amplitude (mV)")
    axes[0].set_title(f"MIT-BIH record {example['record']}: first-channel ECG")
    _paper_axes(axes[0])

    axes[1].plot(time, example["clean"][:n_plot], color="#0f766e", linewidth=1.0)
    peaks = example["detected"]
    peaks = peaks[peaks < n_plot]
    axes[1].scatter(
        peaks / fs,
        example["clean"][peaks],
        s=18,
        color="#dc2626",
        label="Detected R peaks",
        zorder=3,
    )
    axes[1].set_xlabel("Time (s)")
    axes[1].set_ylabel("Filtered ECG (mV)")
    axes[1].set_title("0.5-40 Hz zero-phase band-pass and Pan-Tompkins detections")
    axes[1].legend(loc="upper right")
    _paper_axes(axes[1])
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def save_pan_tompkins_figure(example: Dict[str, Any], path: Path) -> None:
    fs = float(example["fs"])
    n_plot = min(example["raw"].size, int(round(6.0 * fs)))
    x_seconds = np.arange(n_plot) / fs
    fig, axes = plt.subplots(3, 1, figsize=(10.5, 7.5), sharex=True)

    axes[0].plot(x_seconds, example["bandpassed"][:n_plot], linewidth=0.8)
    axes[0].set_title("Pan-Tompkins stage 1: 5-15 Hz band-pass")
    axes[0].set_ylabel("Amplitude")
    _paper_axes(axes[0])

    axes[1].plot(x_seconds, example["squared"][:n_plot], linewidth=0.8, color="#7c3aed")
    axes[1].set_title("Pan-Tompkins stage 2: derivative squared")
    axes[1].set_ylabel("Energy")
    _paper_axes(axes[1])

    integrated = example["integrated"][:n_plot]
    axes[2].plot(x_seconds, integrated, linewidth=0.9, color="#ea580c")
    peaks = example["detected"]
    peaks = peaks[(peaks >= 0) & (peaks < n_plot)]
    axes[2].scatter(peaks / fs, example["integrated"][peaks], s=20, color="#dc2626")
    axes[2].set_title("Pan-Tompkins stage 3: moving-window integration")
    axes[2].set_xlabel("Time (s)")
    axes[2].set_ylabel("Integrated energy")
    _paper_axes(axes[2])

    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def save_class_distribution_figure(class_rows: List[Dict[str, Any]], path: Path) -> None:
    values = np.array(
        [
            [row["count"] for row in class_rows if row["set"] == split]
            for split in ("train", "test")
        ],
        dtype=int,
    )
    fig, ax = plt.subplots(figsize=(8.0, 5.2))
    positions = np.arange(2)
    width = 0.35
    ax.bar(positions - width / 2, values[:, 0], width, label="Normal")
    ax.bar(positions + width / 2, values[:, 1], width, label="Abnormal")
    ax.set_xticks(positions)
    ax.set_xticklabels(["Training records", "Test records"])
    ax.set_ylabel("Number of included heartbeats")
    ax.set_title("Binary class distribution under the record-wise split")
    ax.legend()
    _paper_axes(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def save_confusion_figure(metrics: Dict[str, Any], path: Path) -> None:
    cm = np.asarray(metrics["confusion_matrix"]["array"], dtype=int)
    fig, ax = plt.subplots(figsize=(6.6, 5.6))
    image = ax.imshow(cm, cmap="Blues")
    fig.colorbar(image, ax=ax)
    ax.set_xticks([0, 1], ["Predicted normal", "Predicted abnormal"])
    ax.set_yticks([0, 1], ["True normal", "True abnormal"])
    ax.set_title("Random forest confusion matrix on held-out records")
    threshold = cm.max() / 2.0
    for row in range(2):
        for column in range(2):
            ax.text(
                column,
                row,
                f"{cm[row, column]:,}",
                ha="center",
                va="center",
                fontsize=15,
                color="white" if cm[row, column] > threshold else "black",
            )
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def _pr_curve(y_true: np.ndarray, scores: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    order = np.argsort(-scores, kind="mergesort")
    sorted_y = y_true[order]
    tp = np.cumsum(sorted_y == 1, dtype=float)
    fp = np.cumsum(sorted_y == 0, dtype=float)
    recall = tp / max(float(np.sum(sorted_y == 1)), 1.0)
    precision = tp / np.maximum(tp + fp, 1.0)
    return np.concatenate([[0.0], recall]), np.concatenate([[1.0], precision])


def save_pr_figure(
    y_true: np.ndarray,
    scores_lr: np.ndarray,
    scores_rf: np.ndarray,
    results: Dict[str, Any],
    path: Path,
) -> None:
    fig, ax = plt.subplots(figsize=(7.2, 5.8))
    recall_lr, precision_lr = _pr_curve(y_true, scores_lr)
    recall_rf, precision_rf = _pr_curve(y_true, scores_rf)
    ax.plot(
        recall_lr,
        precision_lr,
        linewidth=1.6,
        label=f"Logistic regression (AP={results['models']['logistic']['pr_auc']:.3f})",
    )
    ax.plot(
        recall_rf,
        precision_rf,
        linewidth=1.8,
        label=f"Random forest (AP={results['models']['random_forest']['pr_auc']:.3f})",
    )
    prevalence = float(np.mean(y_true))
    ax.axhline(prevalence, linestyle="--", color="#64748b", linewidth=1.0)
    ax.text(0.03, prevalence + 0.02, f"Abnormal prevalence={prevalence:.3f}")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    ax.set_title("Precision-recall curves on the held-out records")
    ax.legend(loc="best")
    _paper_axes(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def save_importance_figure(
    feature_names_all: Sequence[str],
    importances: np.ndarray,
    path: Path,
    top_n: int = 15,
) -> None:
    order = np.argsort(importances)[::-1][:top_n]
    labels = [feature_names_all[index] for index in order][::-1]
    values = importances[order][::-1]
    fig, ax = plt.subplots(figsize=(9.0, 6.4))
    ax.barh(np.arange(len(labels)), values)
    ax.set_yticks(np.arange(len(labels)), labels)
    ax.set_xlabel("Mean decrease in impurity")
    ax.set_title("Top predictors in the random forest")
    _paper_axes(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def save_record_f1_figure(
    per_record: Sequence[Dict[str, Any]], path: Path
) -> None:
    ordered = sorted(per_record, key=lambda row: row["random_forest_macro_f1"])
    labels = [row["record"] for row in ordered]
    values = [row["random_forest_macro_f1"] for row in ordered]
    fig, ax = plt.subplots(figsize=(9.0, 6.4))
    ax.barh(np.arange(len(labels)), values)
    ax.set_yticks(np.arange(len(labels)), labels)
    ax.set_xlabel("Macro F1")
    ax.set_xlim(0, 1.02)
    ax.set_title("Random forest macro F1 by held-out record")
    _paper_axes(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def _write_json(path: Path, payload: Any) -> None:
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, allow_nan=True)


def _write_csv(path: Path, rows: Sequence[Dict[str, Any]], fieldnames: Sequence[str]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _per_record_summary(
    records: np.ndarray,
    y_true: np.ndarray,
    predictions: Dict[str, np.ndarray],
    scores: Dict[str, np.ndarray],
) -> List[Dict[str, Any]]:
    rows = []
    for record in sorted(set(records.tolist())):
        mask = records == record
        row: Dict[str, Any] = {
            "record": record,
            "beats": int(mask.sum()),
            "normal": int(np.sum(y_true[mask] == 0)),
            "abnormal": int(np.sum(y_true[mask] == 1)),
        }
        for model_name in ("logistic", "random_forest"):
            metrics = binary_metrics(
                y_true[mask], predictions[model_name][mask], scores[model_name][mask]
            )
            row[f"{model_name}_accuracy"] = metrics["accuracy"]
            row[f"{model_name}_balanced_accuracy"] = metrics["balanced_accuracy"]
            row[f"{model_name}_macro_f1"] = metrics["macro_f1"]
            row[f"{model_name}_normal_recall"] = metrics["per_class"]["normal"]["recall"]
            row[f"{model_name}_abnormal_recall"] = metrics["per_class"]["abnormal"]["recall"]
            row[f"{model_name}_abnormal_precision"] = metrics["per_class"]["abnormal"]["precision"]
        rows.append(row)
    return rows


def run_experiment(config_path: str | Path | None = None) -> Dict[str, Any]:
    """Run data processing, model fitting, evaluation, and result generation."""
    config = load_config(config_path)
    seed = int(config["project"]["random_seed"])
    artifacts = Path(config["paths"]["artifacts_dir"])
    figures = artifacts / "figures"
    figures.mkdir(parents=True, exist_ok=True)

    train_records = list(config["dataset"]["train_records"])
    test_records = list(config["dataset"]["test_records"])
    records_to_process = train_records + test_records

    started = time.time()
    matrices: List[np.ndarray] = []
    labels: List[np.ndarray] = []
    record_arrays: List[np.ndarray] = []
    detection_rows: List[Dict[str, Any]] = []
    example: Dict[str, Any] | None = None
    feature_columns: List[str] | None = None

    for index, record in enumerate(records_to_process, start=1):
        split = "train" if record in train_records else "test"
        print(f"[{index:02d}/{len(records_to_process):02d}] processing {record:03d} ({split})", flush=True)
        result = process_one_record(record, config)
        matrices.append(result.features)
        labels.append(result.labels)
        record_arrays.append(np.full(result.labels.size, result.record, dtype="U3"))
        detection_rows.append(
            {
                "record": result.record,
                "set": split,
                **{k: v for k, v in result.detection.items()},
            }
        )
        feature_columns = feature_names(int(config["features"]["morphology_samples"]))
        if example is None and split == "test":
            example = result.example

    X = np.vstack(matrices)
    y = np.concatenate(labels)
    record_vector = np.concatenate(record_arrays)
    n_train = sum(matrix.shape[0] for matrix in matrices[: len(train_records)])

    X_train = X[:n_train].copy()
    y_train = y[:n_train].copy()
    train_record_vector = record_vector[:n_train]
    X_test = X[n_train:].copy()
    y_test = y[n_train:].copy()
    test_record_vector = record_vector[n_train:]

    if np.unique(y_train).size != 2:
        raise ValueError("Training data must contain both normal and abnormal beats")
    if np.unique(y_test).size != 2:
        raise ValueError("Test data must contain both normal and abnormal beats")

    # Training-only imputation and rhythm-feature standardization.
    medians = np.nanmedian(X_train, axis=0)
    medians[~np.isfinite(medians)] = 0.0
    for column in range(X_train.shape[1]):
        missing_train = ~np.isfinite(X_train[:, column])
        X_train[missing_train, column] = medians[column]
        missing_test = ~np.isfinite(X_test[:, column])
        X_test[missing_test, column] = medians[column]

    rhythm_start = int(config["features"]["morphology_samples"])
    rhythm_mean = np.mean(X_train[:, rhythm_start:], axis=0)
    rhythm_std = np.std(X_train[:, rhythm_start:], axis=0, ddof=0)
    rhythm_std[rhythm_std < 1e-12] = 1.0
    X_train[:, rhythm_start:] = (X_train[:, rhythm_start:] - rhythm_mean) / rhythm_std
    X_test[:, rhythm_start:] = (X_test[:, rhythm_start:] - rhythm_mean) / rhythm_std

    # Models
    lr_params = config["models"]["logistic"]
    logistic = LogisticRegression(
        C=float(lr_params["C"]),
        max_iter=int(lr_params["max_iter"]),
        class_weight=lr_params.get("class_weight"),
        solver="lbfgs",
        random_state=seed,
    )
    rf_params = config["models"]["random_forest"]
    random_forest = RandomForestClassifier(
        n_estimators=int(rf_params["n_estimators"]),
        max_depth=int(rf_params["max_depth"]),
        min_samples_leaf=int(rf_params["min_samples_leaf"]),
        class_weight=rf_params.get("class_weight"),
        n_jobs=int(rf_params["n_jobs"]),
        random_state=seed,
        bootstrap=True,
    )

    print("Training logistic regression...", flush=True)
    logistic.fit(X_train, y_train)
    print("Training random forest...", flush=True)
    random_forest.fit(X_train, y_train)

    predictions = {
        "logistic": logistic.predict(X_test).astype(int),
        "random_forest": random_forest.predict(X_test).astype(int),
    }
    scores = {
        "logistic": logistic.predict_proba(X_test)[:, 1],
        "random_forest": random_forest.predict_proba(X_test)[:, 1],
    }

    model_metrics = {
        name: binary_metrics(y_test, predictions[name], scores[name])
        for name in ("logistic", "random_forest")
    }
    per_record = _per_record_summary(
        test_record_vector, y_test, predictions, scores
    )

    class_rows = [
        {"set": "train", "class": "normal", "count": int(np.sum(y_train == 0))},
        {"set": "train", "class": "abnormal", "count": int(np.sum(y_train == 1))},
        {"set": "test", "class": "normal", "count": int(np.sum(y_test == 0))},
        {"set": "test", "class": "abnormal", "count": int(np.sum(y_test == 1))},
    ]

    train_detection = detection_rows[: len(train_records)]
    test_detection = detection_rows[len(train_records) :]

    def detection_summary(rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
        tp = sum(int(row["tp"]) for row in rows)
        fp = sum(int(row["fp"]) for row in rows)
        fn = sum(int(row["fn"]) for row in rows)
        sensitivity = safe_divide(tp, tp + fn)
        ppv = safe_divide(tp, tp + fp)
        f1 = safe_divide(2.0 * tp, 2.0 * tp + fp + fn)
        return {
            "record_count": len(rows),
            "reference_beats": int(sum(row["reference_beats"] for row in rows)),
            "detected_peaks": int(sum(row["detected_peaks"] for row in rows)),
            "tp": int(tp),
            "fp": int(fp),
            "fn": int(fn),
            "micro_sensitivity": float(sensitivity),
            "micro_ppv": float(ppv),
            "micro_f1": float(f1),
            "macro_sensitivity": float(np.mean([row["sensitivity"] for row in rows])),
            "macro_ppv": float(np.mean([row["ppv"] for row in rows])),
            "macro_f1": float(np.mean([row["f1"] for row in rows])),
        }

    elapsed = time.time() - started
    results: Dict[str, Any] = {
        "project": config["project"],
        "config": config,
        "runtime_seconds": float(elapsed),
        "feature_count": int(X_train.shape[1]),
        "morphology_feature_count": int(config["features"]["morphology_samples"]),
        "sample_counts": {
            "train_total": int(y_train.size),
            "train_normal": int(np.sum(y_train == 0)),
            "train_abnormal": int(np.sum(y_train == 1)),
            "test_total": int(y_test.size),
            "test_normal": int(np.sum(y_test == 0)),
            "test_abnormal": int(np.sum(y_test == 1)),
        },
        "class_distribution": class_rows,
        "detection": {
            "train": detection_summary(train_detection),
            "test": detection_summary(test_detection),
        },
        "models": model_metrics,
        "per_record": per_record,
        "worst_test_records": sorted(
            per_record, key=lambda row: row["random_forest_macro_f1"]
        )[:5],
        "top_features": [
            {
                "feature": feature_columns[index],
                "importance": float(random_forest.feature_importances_[index]),
            }
            for index in np.argsort(random_forest.feature_importances_)[::-1][:15]
        ],
    }

    _write_json(artifacts / "results.json", results)
    _write_csv(
        artifacts / "classification_metrics.csv",
        [
            {
                "model": model_name,
                "accuracy": model_metrics[model_name]["accuracy"],
                "balanced_accuracy": model_metrics[model_name]["balanced_accuracy"],
                "macro_precision": model_metrics[model_name]["macro_precision"],
                "macro_recall": model_metrics[model_name]["macro_recall"],
                "macro_f1": model_metrics[model_name]["macro_f1"],
                "pr_auc": model_metrics[model_name]["pr_auc"],
            }
            for model_name in ("logistic", "random_forest")
        ],
        [
            "model",
            "accuracy",
            "balanced_accuracy",
            "macro_precision",
            "macro_recall",
            "macro_f1",
            "pr_auc",
        ],
    )
    _write_csv(
        artifacts / "per_record_metrics.csv",
        per_record,
        list(per_record[0].keys()),
    )
    _write_csv(
        artifacts / "rpeak_detection_metrics.csv",
        detection_rows,
        list(detection_rows[0].keys()),
    )
    _write_csv(
        artifacts / "class_distribution.csv",
        class_rows,
        ["set", "class", "count"],
    )
    prediction_rows = []
    for index in range(y_test.size):
        prediction_rows.append(
            {
                "record": str(test_record_vector[index]),
                "true_label": int(y_test[index]),
                "logistic_prediction": int(predictions["logistic"][index]),
                "random_forest_prediction": int(predictions["random_forest"][index]),
                "logistic_abnormal_probability": float(scores["logistic"][index]),
                "random_forest_abnormal_probability": float(scores["random_forest"][index]),
            }
        )
    _write_csv(
        artifacts / "predictions.csv",
        prediction_rows,
        list(prediction_rows[0].keys()),
    )

    model_bundle = {
        "logistic": logistic,
        "random_forest": random_forest,
        "feature_names": feature_columns,
        "training_medians": medians,
        "rhythm_mean": rhythm_mean,
        "rhythm_std": rhythm_std,
        "random_seed": seed,
    }
    joblib.dump(model_bundle, artifacts / "models.joblib", compress=3)

    np.savez_compressed(
        artifacts / "processed_dataset.npz",
        X_train=X_train,
        y_train=y_train,
        X_test=X_test,
        y_test=y_test,
        train_records=train_record_vector,
        test_records=test_record_vector,
    )

    assert example is not None
    save_waveform_figure(example, figures / "example_record.png")
    save_pan_tompkins_figure(example, figures / "pan_tompkins_stages.png")
    save_class_distribution_figure(class_rows, figures / "class_distribution.png")
    save_confusion_figure(
        model_metrics["random_forest"], figures / "confusion_matrix_random_forest.png"
    )
    save_pr_figure(y_test, scores["logistic"], scores["random_forest"], results, figures / "precision_recall_curves.png")
    save_importance_figure(
        feature_columns,
        random_forest.feature_importances_,
        figures / "feature_importance.png",
    )
    save_record_f1_figure(per_record, figures / "per_record_macro_f1.png")

    _write_text_summary(artifacts / "results_summary.md", results)
    return results


def _write_text_summary(path: Path, results: Dict[str, Any]) -> None:
    counts = results["sample_counts"]
    lr = results["models"]["logistic"]
    rf = results["models"]["random_forest"]
    train_det = results["detection"]["train"]
    test_det = results["detection"]["test"]

    lines = [
        "# Generated Experiment Summary",
        "",
        "## Included beats",
        "",
        "| Split | Normal | Abnormal | Total |",
        "|---|---:|---:|---:|",
        f"| Training | {counts['train_normal']:,} | {counts['train_abnormal']:,} | {counts['train_total']:,} |",
        f"| Test | {counts['test_normal']:,} | {counts['test_abnormal']:,} | {counts['test_total']:,} |",
        "",
        "## R-peak detection",
        "",
        "| Split | Sensitivity | PPV | F1 | TP | FP | FN |",
        "|---|---:|---:|---:|---:|---:|---:|",
        f"| Training | {train_det['micro_sensitivity']:.4f} | {train_det['micro_ppv']:.4f} | {train_det['micro_f1']:.4f} | {train_det['tp']:,} | {train_det['fp']:,} | {train_det['fn']:,} |",
        f"| Test | {test_det['micro_sensitivity']:.4f} | {test_det['micro_ppv']:.4f} | {test_det['micro_f1']:.4f} | {test_det['tp']:,} | {test_det['fp']:,} | {test_det['fn']:,} |",
        "",
        "## Test-set classification",
        "",
        "| Model | Accuracy | Balanced accuracy | Macro precision | Macro recall | Macro F1 | PR-AUC |",
        "|---|---:|---:|---:|---:|---:|---:|",
        f"| Logistic regression | {lr['accuracy']:.4f} | {lr['balanced_accuracy']:.4f} | {lr['macro_precision']:.4f} | {lr['macro_recall']:.4f} | {lr['macro_f1']:.4f} | {lr['pr_auc']:.4f} |",
        f"| Random forest | {rf['accuracy']:.4f} | {rf['balanced_accuracy']:.4f} | {rf['macro_precision']:.4f} | {rf['macro_recall']:.4f} | {rf['macro_f1']:.4f} | {rf['pr_auc']:.4f} |",
        "",
        "## Random forest confusion matrix",
        "",
        f"- True negatives: {rf['confusion_matrix']['tn']:,}",
        f"- False positives: {rf['confusion_matrix']['fp']:,}",
        f"- False negatives: {rf['confusion_matrix']['fn']:,}",
        f"- True positives: {rf['confusion_matrix']['tp']:,}",
        "",
        "## Lowest-performing test records by random-forest macro F1",
        "",
        "| Record | Beats | Abnormal | Macro F1 | Balanced accuracy |",
        "|---|---:|---:|---:|---:|",
    ]
    for row in results["worst_test_records"]:
        lines.append(
            f"| {row['record']} | {row['beats']:,} | {row['abnormal']:,} | "
            f"{row['random_forest_macro_f1']:.4f} | {row['random_forest_balanced_accuracy']:.4f} |"
        )
    lines.extend(
        [
            "",
            "## Most important random-forest predictors",
            "",
            "| Feature | Importance |",
            "|---|---:|",
        ]
    )
    for row in results["top_features"]:
        lines.append(f"| {row['feature']} | {row['importance']:.6f} |")
    lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")
