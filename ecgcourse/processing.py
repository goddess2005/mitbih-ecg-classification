"""ECG signal processing, R-peak detection, matching, and feature extraction."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Sequence, Tuple

import numpy as np
from scipy.signal import butter, detrend, find_peaks, sosfiltfilt


NORMAL_SYMBOLS = frozenset("NLRej")
ABNORMAL_SYMBOLS = frozenset("AaJSVrFE")
# Symbols treated as heartbeats for detector evaluation. Unknown symbols are ignored.
BEAT_SYMBOLS = frozenset("NLRejBAaJSVrFEn/fQ")


@dataclass
class PanTompkinsResult:
    """Pan-Tompkins intermediate signals and detected R-peak sample locations."""

    peaks: np.ndarray
    bandpassed: np.ndarray
    derivative: np.ndarray
    squared: np.ndarray
    integrated: np.ndarray
    candidate_count: int


def preprocess_ecg(
    signal: np.ndarray,
    fs: float,
    lowcut_hz: float = 0.5,
    highcut_hz: float = 40.0,
    order: int = 4,
) -> np.ndarray:
    """Detrend and zero-phase band-pass filter an ECG signal."""
    x = np.asarray(signal, dtype=float).reshape(-1)
    if x.size < max(16, order * 4 + 1):
        raise ValueError("ECG signal is too short for the requested filter")
    if not (0.0 < lowcut_hz < highcut_hz < fs / 2.0):
        raise ValueError("Filter frequencies must satisfy 0 < low < high < fs/2")
    x = detrend(x, type="linear")
    sos = butter(order, [lowcut_hz, highcut_hz], btype="bandpass", fs=fs, output="sos")
    filtered = sosfiltfilt(sos, x)
    if not np.all(np.isfinite(filtered)):
        raise ValueError("Filtered ECG contains non-finite values")
    return np.asarray(filtered, dtype=float)


def pan_tompkins(signal: np.ndarray, fs: float, config: Dict[str, Any]) -> PanTompkinsResult:
    """Detect QRS complexes with a Pan-Tompkins-style energy pipeline.

    The implementation performs a 5-15 Hz band-pass, differentiation, squaring,
    moving-window integration, adaptive thresholding, T-wave rejection, a
    refractory constraint, and local QRS-slope refinement.
    """
    x = np.asarray(signal, dtype=float).reshape(-1)
    params = config["pan_tompkins"]

    low = float(params["bandpass_low_hz"])
    high = float(params["bandpass_high_hz"])
    order = int(params["bandpass_order"])
    sos = butter(order, [low, high], btype="bandpass", fs=fs, output="sos")
    bp = np.asarray(sosfiltfilt(sos, x), dtype=float)

    derivative = np.gradient(bp) * fs
    squared = derivative ** 2
    window = max(1, int(round(float(params["integration_window_s"]) * fs)))
    integrated = np.convolve(squared, np.ones(window) / window, mode="same")

    min_distance = max(1, int(round(float(params["candidate_min_distance_s"]) * fs)))
    candidates, _ = find_peaks(integrated, distance=min_distance)
    if candidates.size < 2:
        raise ValueError("Pan-Tompkins produced fewer than two candidate peaks")

    values = integrated[candidates]
    # Select an amplitude threshold adaptively for this recording.  Candidate
    # energies are dominated by two groups: QRS complexes and smaller T/noise
    # peaks.  The largest gap in log-energy within a stable quantile range
    # separates those groups without using expert annotations.
    min_fraction = float(params["log_gap_min_fraction"])
    max_fraction = float(params["log_gap_max_fraction"])
    log_values = np.log10(np.maximum(values, np.finfo(float).tiny))
    sorted_log = np.sort(log_values)
    n_values = sorted_log.size
    lo = max(1, int(np.floor(n_values * min_fraction)))
    hi = min(n_values - 2, int(np.floor(n_values * max_fraction)))
    if hi < lo:
        threshold = float(np.median(values))
    else:
        gaps = np.diff(sorted_log)
        split_index = lo + int(np.argmax(gaps[lo : hi + 1]))
        threshold = 10.0 ** (0.5 * (sorted_log[split_index] + sorted_log[split_index + 1]))

    refractory = float(params["refractory_s"]) * fs
    t_wave_window = float(params["t_wave_window_s"]) * fs
    t_wave_ratio = float(params["t_wave_slope_ratio"])

    accepted_list = []
    for candidate, value in zip(candidates, values):
        if value <= threshold:
            continue
        if accepted_list:
            gap = int(candidate) - int(accepted_list[-1])
            if gap < refractory:
                continue
            t_wave_like = (
                gap < t_wave_window
                and value < t_wave_ratio * float(integrated[accepted_list[-1]])
            )
            if t_wave_like:
                continue
        accepted_list.append(int(candidate))

    if not accepted_list:
        raise ValueError("Pan-Tompkins found no QRS candidates above the adaptive threshold")
    accepted = np.asarray(accepted_list, dtype=int)

    # Move integrated-energy peaks to the strongest nearby QRS slope.
    radius = max(1, int(round(float(params["search_radius_s"]) * fs)))
    refined = np.empty(accepted.size, dtype=int)
    slope = np.abs(derivative)
    for index, candidate in enumerate(accepted):
        lo = max(0, int(candidate) - radius)
        hi = min(slope.size, int(candidate) + radius + 1)
        refined[index] = lo + int(np.argmax(slope[lo:hi]))

    refined = np.unique(refined)
    refined.sort()

    return PanTompkinsResult(
        peaks=refined,
        bandpassed=bp,
        derivative=derivative,
        squared=squared,
        integrated=integrated,
        candidate_count=int(candidates.size),
    )


def normalize_annotation_symbols(symbols: Sequence[Any]) -> List[str]:
    """Convert WFDB annotation symbols to a list of single-character strings."""
    normalized: List[str] = []
    for symbol in symbols:
        if isinstance(symbol, bytes):
            symbol = symbol.decode("ascii", errors="replace")
        text = str(symbol)
        normalized.append(text[0] if text else "?")
    return normalized


def one_to_one_match(
    detected: Sequence[int],
    reference: Sequence[int],
    tolerance_samples: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Greedily match two sorted peak sequences with a maximum time difference."""
    detected_array = np.asarray(detected, dtype=int).reshape(-1)
    reference_array = np.asarray(reference, dtype=int).reshape(-1)
    detected_indices: List[int] = []
    reference_indices: List[int] = []
    i = 0
    j = 0
    while i < detected_array.size and j < reference_array.size:
        difference = int(detected_array[i]) - int(reference_array[j])
        if abs(difference) <= tolerance_samples:
            detected_indices.append(i)
            reference_indices.append(j)
            i += 1
            j += 1
        elif difference < 0:
            i += 1
        else:
            j += 1
    return np.asarray(detected_indices, dtype=int), np.asarray(reference_indices, dtype=int)


def label_from_symbol(symbol: str) -> int:
    """Map a MIT-BIH annotation to normal (0), abnormal (1), or excluded (-1)."""
    if symbol in NORMAL_SYMBOLS:
        return 0
    if symbol in ABNORMAL_SYMBOLS:
        return 1
    return -1


def detection_metrics(
    detected: Sequence[int],
    reference: Sequence[int],
    tolerance_samples: int,
) -> Dict[str, Any]:
    """Match peaks and calculate detection sensitivity, PPV, and F1."""
    detected_array = np.asarray(detected, dtype=int).reshape(-1)
    reference_array = np.asarray(reference, dtype=int).reshape(-1)
    detected_indices, reference_indices = one_to_one_match(
        detected_array, reference_array, tolerance_samples
    )
    tp = int(detected_indices.size)
    fp = int(detected_array.size - tp)
    fn = int(reference_array.size - tp)
    sensitivity = tp / (tp + fn) if tp + fn else float("nan")
    ppv = tp / (tp + fp) if tp + fp else float("nan")
    f1 = 2.0 * tp / (2.0 * tp + fp + fn) if 2 * tp + fp + fn else float("nan")
    return {
        "detected_peaks": int(detected_array.size),
        "reference_beats": int(reference_array.size),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "sensitivity": float(sensitivity),
        "ppv": float(ppv),
        "f1": float(f1),
        "detected_indices": detected_indices,
        "reference_indices": reference_indices,
    }


def _resample_beat(beat: np.ndarray, output_length: int) -> np.ndarray:
    source = np.asarray(beat, dtype=float).reshape(-1)
    x_source = np.linspace(0.0, 1.0, source.size)
    x_target = np.linspace(0.0, 1.0, int(output_length))
    resampled = np.interp(x_target, x_source, source)
    std = float(np.std(resampled))
    if std < 1e-10:
        raise ValueError("Beat segment is almost constant")
    return (resampled - float(np.mean(resampled))) / std


def extract_beat_features(
    clean_signal: np.ndarray,
    detected_peaks: Sequence[int],
    matched_detected_indices: Sequence[int],
    matched_reference_indices: Sequence[int],
    reference_symbols: Sequence[str],
    fs: float,
    config: Dict[str, Any],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[str]]:
    """Extract morphology and rhythm features for included matched beats.

    Returns the feature matrix, binary labels, source reference indices, and
    human-readable feature names.
    """
    params = config["features"]
    detected = np.asarray(detected_peaks, dtype=int).reshape(-1)
    det_match = np.asarray(matched_detected_indices, dtype=int).reshape(-1)
    ref_match = np.asarray(matched_reference_indices, dtype=int).reshape(-1)
    symbols = list(reference_symbols)

    matched_samples = detected[det_match]
    rr = np.diff(matched_samples) / float(fs)
    before = int(round(float(params["segment_before_s"]) * fs))
    after = int(round(float(params["segment_after_s"]) * fs))
    offsets = np.arange(-before, after + 1, dtype=int)
    morph_samples = int(params["morphology_samples"])
    radius = int(params["local_rr_radius"])

    features: List[np.ndarray] = []
    labels: List[int] = []
    source_reference_indices: List[int] = []

    for matched_index in range(matched_samples.size):
        ref_index = int(ref_match[matched_index])
        label = label_from_symbol(symbols[ref_index])
        if label < 0:
            continue
        center = int(matched_samples[matched_index])
        locations = center + offsets
        if locations[0] < 0 or locations[-1] >= clean_signal.size:
            continue
        try:
            morphology = _resample_beat(clean_signal[locations], morph_samples)
        except ValueError:
            continue

        if matched_index == 0:
            previous_rr = np.nan
            rr_ratio = np.nan
            rr_variability = np.nan
        else:
            previous_rr = float(rr[matched_index - 1])
            lo = max(0, matched_index - 1 - radius)
            hi = min(rr.size, matched_index + radius)
            local = rr[lo:hi]
            local_median = float(np.nanmedian(local))
            local_std = float(np.nanstd(local, ddof=1)) if local.size > 1 else np.nan
            rr_ratio = previous_rr / max(local_median, 1e-8)
            rr_variability = local_std / max(local_median, 1e-8)

        features.append(
            np.concatenate(
                [morphology, np.array([previous_rr, rr_ratio, rr_variability])]
            )
        )
        labels.append(int(label))
        source_reference_indices.append(ref_index)

    if not features:
        matrix = np.empty((0, morph_samples + 3), dtype=float)
    else:
        matrix = np.vstack(features)
    return (
        matrix,
        np.asarray(labels, dtype=int),
        np.asarray(source_reference_indices, dtype=int),
        feature_names(morph_samples),
    )


def feature_names(morphology_samples: int) -> List[str]:
    """Return stable names for all features."""
    names = [f"Waveform_{i:02d}" for i in range(1, morphology_samples + 1)]
    names.extend(
        [
            "Previous_RR",
            "RR_Ratio_To_LocalMedian",
            "Local_RR_Variability",
        ]
    )
    return names
