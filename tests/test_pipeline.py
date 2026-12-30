"""Focused tests for split integrity, filtering, matching, and label mapping."""

from __future__ import annotations

import numpy as np

from ecgcourse.config import load_config
from ecgcourse.processing import (
    detection_metrics,
    label_from_symbol,
    one_to_one_match,
    pan_tompkins,
    preprocess_ecg,
)


def test_record_split_is_disjoint_and_complete() -> None:
    config = load_config()
    train = set(config["dataset"]["train_records"])
    test = set(config["dataset"]["test_records"])
    assert not train.intersection(test)
    assert len(train) == 22
    assert len(test) == 21


def test_binary_annotation_mapping() -> None:
    for symbol in "NLRej":
        assert label_from_symbol(symbol) == 0
    for symbol in "AaJSVrFE":
        assert label_from_symbol(symbol) == 1
    for symbol in "f/Q?":
        assert label_from_symbol(symbol) == -1


def test_one_to_one_peak_matching() -> None:
    detected = np.array([10, 100, 190, 300])
    reference = np.array([105, 180, 310, 400])
    det_index, ref_index = one_to_one_match(detected, reference, tolerance_samples=15)
    assert det_index.tolist() == [1, 2, 3]
    assert ref_index.tolist() == [0, 1, 2]
    metrics = detection_metrics(detected, reference, tolerance_samples=15)
    assert metrics["tp"] == 3
    assert metrics["fp"] == 1
    assert metrics["fn"] == 1


def test_filter_and_pan_tompkins_on_periodic_qrs() -> None:
    fs = 360
    t = np.arange(12 * fs) / fs
    ecg = 0.02 * np.sin(2 * np.pi * 0.2 * t)
    true_peaks = []
    for beat_time in np.arange(0.5, 11.5, 0.8):
        center = int(round(beat_time * fs))
        width = int(round(0.03 * fs))
        idx = np.arange(center - width, center + width + 1)
        x = (idx - center) / fs
        ecg[idx] += np.exp(-0.5 * (x / 0.010) ** 2) - 0.25 * np.exp(
            -0.5 * ((x - 0.028) / 0.012) ** 2
        )
        true_peaks.append(center)
    filtered = preprocess_ecg(ecg, fs)
    assert filtered.shape == ecg.shape
    assert np.all(np.isfinite(filtered))
    result = pan_tompkins(ecg, fs, load_config())
    assert result.peaks.size >= len(true_peaks) - 1
    matched_det, matched_ref = one_to_one_match(result.peaks, true_peaks, 0.08 * fs)
    assert matched_det.size >= len(true_peaks) - 1
    precision_like = matched_det.size / result.peaks.size
    assert precision_like >= 0.8
