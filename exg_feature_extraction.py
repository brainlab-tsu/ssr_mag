"""Configurable-band features for facial ExG silent-speech decoding."""

from __future__ import annotations

from typing import Dict, Sequence

import numpy as np
from scipy.signal import hilbert, welch
from scipy.stats import kurtosis, skew
from sklearn.covariance import LedoitWolf


EPSILON = np.finfo(np.float64).eps
DEFAULT_LOW_FREQUENCY_HZ = 1.0
DEFAULT_HIGH_FREQUENCY_HZ = 240.0

VALID_FEATURES: tuple[str, ...] = (
    # Broadband spectral features
    "bandpower",
    "psd",
    "mpf",
    "spectral_centroid",
    "median_frequency",
    "spectral_entropy",
    "spectral_flatness",
    # Multichannel spatial features
    "covar",
    "log_cov",
    "log_euclidean_covar",
    "log_eigen",
    # Amplitude and waveform features
    "mean",
    "var",
    "logvar",
    "rms",
    "rmsq",
    "mav",
    "iemg",
    "ptp",
    "crest_factor",
    "zcr",
    "wl",
    "ssc",
    "wamp",
    "kurtosis",
    "skew",
    # Dynamics and envelopes
    "hjorth",
    "hjorth_activity",
    "hjorth_mobility",
    "hjorth_complexity",
    "tkeo",
    "envelope_burstiness",
    "envelope_hjorth",
    # Optional nonlinear morphology features
    "higuchi_fd",
    "katz_fd",
    "petrosian_fd",
)


def _validate_trial(trial_data: np.ndarray, fs: float) -> np.ndarray:
    trial = np.asarray(trial_data, dtype=np.float64)
    if trial.ndim != 2:
        raise ValueError("trial_data must have shape (channels, samples).")
    if trial.shape[0] < 2 or trial.shape[1] < 4:
        raise ValueError(f"trial_data is too small: {trial.shape}.")
    if not np.isfinite(trial).all():
        raise ValueError("trial_data contains NaN or infinite values.")
    if fs <= 0 or not np.isfinite(fs):
        raise ValueError("fs must be positive and finite.")
    return trial


def _frequency_limits(
    fs: float,
    low_frequency: float = DEFAULT_LOW_FREQUENCY_HZ,
    high_frequency: float = DEFAULT_HIGH_FREQUENCY_HZ,
) -> tuple[float, float]:
    nyquist = fs / 2.0
    upper = min(float(high_frequency), nyquist * 0.98)
    lower = float(low_frequency)
    if not 0 <= lower < upper:
        raise ValueError(
            f"Invalid spectral limits {lower}-{upper:.3f} Hz for fs={fs:.3f} Hz."
        )
    return lower, upper


def _welch_psd(trial: np.ndarray, fs: float) -> tuple[np.ndarray, np.ndarray]:
    # A one-second Welch segment provides approximately 1 Hz resolution at
    # 500 Hz while the 1.5-second trial still permits overlapping averages.
    nperseg = min(trial.shape[1], max(16, int(round(fs))))
    noverlap = min(nperseg - 1, nperseg // 2)
    frequencies, power = welch(
        trial,
        fs=fs,
        axis=1,
        nperseg=nperseg,
        noverlap=noverlap,
        detrend="constant",
        scaling="density",
    )
    return frequencies, np.maximum(power, EPSILON)


def _band_spectrum(
    trial: np.ndarray,
    fs: float,
    low_frequency: float = DEFAULT_LOW_FREQUENCY_HZ,
    high_frequency: float = DEFAULT_HIGH_FREQUENCY_HZ,
) -> tuple[np.ndarray, np.ndarray]:
    frequencies, power = _welch_psd(trial, fs)
    low, high = _frequency_limits(
        fs,
        low_frequency=low_frequency,
        high_frequency=high_frequency,
    )
    mask = (frequencies >= low) & (frequencies <= high)
    if mask.sum() < 2:
        raise ValueError(
            f"The {low:g}–{high:g} Hz spectral interval contains too few bins."
        )
    return frequencies[mask], power[:, mask]


def _opm_matched_covariance(trial: np.ndarray) -> np.ndarray:
    """Return the covariance representation used in the OPM analysis.

    The primary matched benchmark deliberately uses ordinary sample
    covariance and excludes diagonal terms when vectorized.  Do not replace
    this with a shrinkage estimator: doing so would make the OPM and ExG
    feature definitions different.
    """
    covariance = np.cov(trial, rowvar=True, ddof=1)
    covariance = np.asarray(covariance, dtype=np.float64)
    if covariance.shape != (trial.shape[0], trial.shape[0]):
        raise ValueError(
            "Covariance shape does not match the number of ExG channels: "
            f"{covariance.shape} versus {trial.shape[0]}."
        )
    return (covariance + covariance.T) / 2.0


def _regularized_covariance(trial: np.ndarray) -> np.ndarray:
    """Return an SPD covariance matrix for log-covariance features only."""
    covariance = LedoitWolf(assume_centered=False).fit(trial.T).covariance_
    covariance = (covariance + covariance.T) / 2.0
    floor = max(
        float(np.trace(covariance)) / covariance.shape[0] * 1e-10,
        EPSILON,
    )
    return covariance + np.eye(covariance.shape[0]) * floor


def _upper_triangle(
    matrix: np.ndarray,
    *,
    include_diagonal: bool,
    isometric: bool = False,
) -> np.ndarray:
    rows, columns = np.triu_indices(
        matrix.shape[0], k=0 if include_diagonal else 1
    )
    vector = matrix[rows, columns].copy()
    if isometric:
        vector[rows != columns] *= np.sqrt(2.0)
    return vector


def _matrix_log_spd(matrix: np.ndarray) -> np.ndarray:
    eigenvalues, eigenvectors = np.linalg.eigh(matrix)
    floor = max(float(np.max(eigenvalues)) * 1e-12, EPSILON)
    log_values = np.log(np.maximum(eigenvalues, floor))
    return (eigenvectors * log_values) @ eigenvectors.T


def _robust_threshold(trial: np.ndarray, fraction: float = 0.10) -> np.ndarray:
    """Return one amplitude threshold per channel for ZCR, SSC, and WAMP."""
    channel_median = np.median(trial, axis=1, keepdims=True)
    mad = np.median(np.abs(trial - channel_median), axis=1, keepdims=True)
    robust_sigma = 1.4826 * mad
    standard_deviation = np.std(trial, axis=1, keepdims=True)
    scale = np.where(robust_sigma > EPSILON, robust_sigma, standard_deviation)
    return np.maximum(fraction * scale, EPSILON)


def _hjorth_components(trial: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    activity = np.var(trial, axis=1)
    first_difference = np.diff(trial, axis=1)
    second_difference = np.diff(first_difference, axis=1)
    first_variance = np.var(first_difference, axis=1)
    second_variance = np.var(second_difference, axis=1)
    mobility = np.sqrt(first_variance / np.maximum(activity, EPSILON))
    derivative_mobility = np.sqrt(
        second_variance / np.maximum(first_variance, EPSILON)
    )
    complexity = derivative_mobility / np.maximum(mobility, EPSILON)
    return activity, mobility, complexity


def _envelope_hjorth(trial: np.ndarray) -> np.ndarray:
    envelope = np.abs(hilbert(trial, axis=1))
    activity, mobility, complexity = _hjorth_components(envelope)
    return np.column_stack(
        (np.log(np.maximum(activity, EPSILON)), mobility, complexity)
    ).reshape(-1)


def _higuchi_fd(trial: np.ndarray, kmax: int = 5) -> np.ndarray:
    n_samples = trial.shape[1]
    if n_samples <= kmax + 1:
        raise ValueError("Trial is too short for Higuchi fractal dimension.")
    x = np.log(1.0 / np.arange(1, kmax + 1, dtype=float))
    x_centered = x - x.mean()
    denominator = np.sum(x_centered**2)
    output = np.empty(trial.shape[0], dtype=float)

    for channel_index, channel in enumerate(trial):
        lengths = []
        for k in range(1, kmax + 1):
            length_for_k = 0.0
            valid_offsets = 0
            for offset in range(k):
                subsequence = channel[offset::k]
                if subsequence.size < 2:
                    continue
                normalization = (n_samples - 1) / (
                    (subsequence.size - 1) * k
                )
                length_for_k += (
                    np.sum(np.abs(np.diff(subsequence))) * normalization
                )
                valid_offsets += 1
            lengths.append(length_for_k / max(valid_offsets, 1))
        y = np.log(np.maximum(lengths, EPSILON))
        output[channel_index] = np.sum(x_centered * (y - y.mean())) / denominator
    return output


def _katz_fd(trial: np.ndarray) -> np.ndarray:
    differences = np.diff(trial, axis=1)
    path_length = np.sum(np.abs(differences), axis=1)
    maximum_distance = np.max(np.abs(trial - trial[:, :1]), axis=1)
    n_steps = trial.shape[1] - 1
    denominator = np.log10(
        np.maximum(maximum_distance / np.maximum(path_length, EPSILON), EPSILON)
    ) + np.log10(n_steps)
    return np.log10(n_steps) / np.maximum(denominator, EPSILON)


def _petrosian_fd(trial: np.ndarray) -> np.ndarray:
    n_samples = trial.shape[1]
    differences = np.diff(trial, axis=1)
    sign_changes = np.sum(
        np.diff(np.signbit(differences), axis=1), axis=1
    )
    return np.log10(n_samples) / (
        np.log10(n_samples)
        + np.log10(
            n_samples / (n_samples + 0.4 * sign_changes + EPSILON)
        )
    )


def compute_csd(
    data: np.ndarray,
    window: int,
    overlap: float,
    fs: float = 500.0,
) -> np.ndarray:
    """Compatibility helper returning complex cross-spectral density."""
    trial = _validate_trial(data, fs)
    if window < 2 or window > trial.shape[1]:
        raise ValueError("window must be between 2 and the trial sample count.")
    if not 0 <= overlap < 1:
        raise ValueError("overlap must be in [0, 1).")

    step = max(1, int(round(window * (1.0 - overlap))))
    taper = np.hanning(window)
    taper_energy = np.sum(taper**2)
    segments = []
    for start in range(0, trial.shape[1] - window + 1, step):
        segment = trial[:, start : start + window]
        segment = (segment - segment.mean(axis=1, keepdims=True)) * taper
        spectrum = np.fft.rfft(segment, axis=1)
        segments.append(
            np.einsum("cf,df->cdf", spectrum, spectrum.conj())
            / (fs * taper_energy)
        )
    if not segments:
        raise ValueError("No CSD windows could be formed.")
    return np.mean(np.stack(segments, axis=0), axis=0)


def extract_mpf_features(
    data: np.ndarray,
    fs: float = 500.0,
    *,
    low_frequency: float = DEFAULT_LOW_FREQUENCY_HZ,
    high_frequency: float = DEFAULT_HIGH_FREQUENCY_HZ,
    **_: object,
) -> np.ndarray:
    """Return mean power frequency within the requested band per channel."""
    trial = _validate_trial(data, fs)
    frequencies, power = _band_spectrum(
        trial,
        fs,
        low_frequency=low_frequency,
        high_frequency=high_frequency,
    )
    numerator = np.sum(power * frequencies, axis=1)
    denominator = np.sum(power, axis=1)
    return numerator / np.maximum(denominator, EPSILON)


def extract_features(
    trial_data: np.ndarray,
    feature_name: str,
    fs: float = 500.0,
    *,
    low_frequency: float = DEFAULT_LOW_FREQUENCY_HZ,
    high_frequency: float = DEFAULT_HIGH_FREQUENCY_HZ,
) -> np.ndarray:
    """Extract one finite feature vector from a band-limited facial ExG trial."""
    trial = _validate_trial(trial_data, fs)
    name = feature_name.lower().strip()
    if name not in VALID_FEATURES:
        raise ValueError(
            f"Unknown feature {feature_name!r}. Valid features: "
            + ", ".join(VALID_FEATURES)
        )

    if name in {
        "bandpower",
        "psd",
        "mpf",
        "spectral_centroid",
        "median_frequency",
        "spectral_entropy",
        "spectral_flatness",
    }:
        frequencies, power = _band_spectrum(
            trial,
            fs,
            low_frequency=low_frequency,
            high_frequency=high_frequency,
        )

        if name == "bandpower":
            integrated = np.trapezoid(power, frequencies, axis=1)
            features = np.log10(np.maximum(integrated, EPSILON))
        elif name == "psd":
            features = np.log10(power).reshape(-1)
        elif name in {"mpf", "spectral_centroid"}:
            features = np.sum(power * frequencies, axis=1) / np.maximum(
                np.sum(power, axis=1), EPSILON
            )
        elif name == "median_frequency":
            cumulative = np.cumsum(power, axis=1)
            half_power = cumulative[:, -1:] / 2.0
            indices = np.argmax(cumulative >= half_power, axis=1)
            features = frequencies[indices]
        elif name == "spectral_entropy":
            normalized = power / np.maximum(
                np.sum(power, axis=1, keepdims=True), EPSILON
            )
            entropy = -np.sum(
                normalized * np.log2(np.maximum(normalized, EPSILON)), axis=1
            )
            features = entropy / np.log2(power.shape[1])
        else:
            geometric_mean = np.exp(np.mean(np.log(power), axis=1))
            arithmetic_mean = np.mean(power, axis=1)
            features = geometric_mean / np.maximum(arithmetic_mean, EPSILON)

    elif name in {"covar", "log_cov", "log_euclidean_covar", "log_eigen"}:
        if name == "covar":
            # Exact primary OPM representation: ordinary covariance with the
            # unique off-diagonal terms only (16 channels -> 120 features).
            covariance = _opm_matched_covariance(trial)
            features = _upper_triangle(
                covariance, include_diagonal=False
            )
        else:
            covariance = _regularized_covariance(trial)

        if name in {"log_cov", "log_euclidean_covar"}:
            features = _upper_triangle(
                _matrix_log_spd(covariance),
                include_diagonal=True,
                isometric=True,
            )
        elif name == "log_eigen":
            features = np.log(
                np.maximum(np.linalg.eigvalsh(covariance), EPSILON)
            )

    elif name == "mean":
        features = np.mean(trial, axis=1)
    elif name in {"var", "hjorth_activity"}:
        features = np.var(trial, axis=1, ddof=1)
    elif name == "logvar":
        features = np.log(
            np.maximum(np.var(trial, axis=1, ddof=1), EPSILON)
        )
    elif name == "rms":
        features = np.sqrt(np.mean(trial**2, axis=1))
    elif name == "rmsq":
        features = np.sqrt(np.mean(trial**4, axis=1))
    elif name == "mav":
        features = np.mean(np.abs(trial), axis=1)
    elif name == "iemg":
        features = np.sum(np.abs(trial), axis=1)
    elif name == "ptp":
        features = np.ptp(trial, axis=1)
    elif name == "crest_factor":
        peak = np.max(np.abs(trial), axis=1)
        rms = np.sqrt(np.mean(trial**2, axis=1))
        features = peak / np.maximum(rms, EPSILON)
    elif name == "zcr":
        centered = trial - np.mean(trial, axis=1, keepdims=True)
        threshold = _robust_threshold(centered)
        sign_crossing = centered[:, :-1] * centered[:, 1:] < 0
        sufficient_change = np.abs(np.diff(centered, axis=1)) >= threshold
        features = np.mean(sign_crossing & sufficient_change, axis=1)
    elif name == "wl":
        features = np.sum(np.abs(np.diff(trial, axis=1)), axis=1)
    elif name == "ssc":
        threshold = _robust_threshold(trial)
        left_slope = trial[:, 1:-1] - trial[:, :-2]
        right_slope = trial[:, 1:-1] - trial[:, 2:]
        is_turning_point = left_slope * right_slope > 0
        sufficient_change = np.maximum(
            np.abs(left_slope), np.abs(right_slope)
        ) >= threshold
        features = np.sum(is_turning_point & sufficient_change, axis=1)
    elif name == "wamp":
        threshold = _robust_threshold(trial)
        features = np.sum(
            np.abs(np.diff(trial, axis=1)) >= threshold, axis=1
        )
    elif name == "kurtosis":
        features = kurtosis(trial, axis=1, fisher=True, bias=False)
    elif name == "skew":
        features = skew(trial, axis=1, bias=False)
    elif name in {
        "hjorth",
        "hjorth_mobility",
        "hjorth_complexity",
    }:
        activity, mobility, complexity = _hjorth_components(trial)
        if name == "hjorth":
            features = np.column_stack(
                (np.log(np.maximum(activity, EPSILON)), mobility, complexity)
            ).reshape(-1)
        elif name == "hjorth_mobility":
            features = mobility
        else:
            features = complexity
    elif name == "tkeo":
        energy = trial[:, 1:-1] ** 2 - trial[:, :-2] * trial[:, 2:]
        features = np.log(np.mean(np.abs(energy), axis=1) + EPSILON)
    elif name == "envelope_burstiness":
        envelope = np.abs(hilbert(trial, axis=1))
        envelope_mean = np.mean(envelope, axis=1)
        features = np.var(envelope, axis=1) / np.maximum(
            envelope_mean**2, EPSILON
        )
    elif name == "envelope_hjorth":
        features = _envelope_hjorth(trial)
    elif name == "higuchi_fd":
        features = _higuchi_fd(trial)
    elif name == "katz_fd":
        features = _katz_fd(trial)
    elif name == "petrosian_fd":
        features = _petrosian_fd(trial)
    else:  # pragma: no cover - guarded by VALID_FEATURES
        raise ValueError(f"Feature route is not implemented: {name}")

    vector = np.asarray(features, dtype=np.float64).reshape(-1)
    if vector.size == 0 or not np.isfinite(vector).all():
        raise ValueError(f"Feature {name!r} produced an invalid vector.")
    return vector


def extract_feature_matrix(
    epochs: np.ndarray,
    feature_name: str,
    fs: float,
    *,
    low_frequency: float = DEFAULT_LOW_FREQUENCY_HZ,
    high_frequency: float = DEFAULT_HIGH_FREQUENCY_HZ,
) -> np.ndarray:
    """Extract one consistently sized feature vector per filtered ExG trial."""
    epoch_array = np.asarray(epochs, dtype=np.float64)
    if epoch_array.ndim != 3:
        raise ValueError("epochs must have shape (trials, channels, samples).")
    vectors = [
        extract_features(
            trial,
            feature_name,
            fs,
            low_frequency=low_frequency,
            high_frequency=high_frequency,
        )
        for trial in epoch_array
    ]
    lengths = {vector.size for vector in vectors}
    if len(lengths) != 1:
        raise ValueError(
            f"Feature {feature_name!r} produced inconsistent vector lengths: "
            f"{lengths}."
        )
    matrix = np.stack(vectors, axis=0)
    if not np.isfinite(matrix).all():
        raise ValueError(f"Feature matrix {feature_name!r} contains invalid values.")
    return matrix


def available_features(
    low_frequency: float = DEFAULT_LOW_FREQUENCY_HZ,
    high_frequency: float = DEFAULT_HIGH_FREQUENCY_HZ,
) -> Dict[str, str]:
    """Return concise feature descriptions."""
    band = f"{float(low_frequency):g}–{float(high_frequency):g} Hz"
    descriptions = {
        "bandpower": f"log total power across {band} per channel",
        "psd": f"{band} log Welch spectrum per channel",
        "mpf": f"mean power frequency across {band}",
        "spectral_centroid": "alias of mean power frequency",
        "median_frequency": "frequency dividing broadband power in half",
        "spectral_entropy": "normalized entropy of the broadband spectrum",
        "spectral_flatness": "geometric-to-arithmetic spectral power ratio",
        "covar": "regularized channel covariance including its diagonal",
        "log_cov": "log-Euclidean regularized covariance",
        "log_euclidean_covar": "alias of log_cov",
        "log_eigen": "log eigenvalues of regularized covariance",
        "zcr": "adaptive-threshold zero-crossing rate",
        "ssc": "adaptive-threshold slope-sign changes",
        "wamp": "adaptive-threshold Willison amplitude",
        "tkeo": "log mean absolute Teager–Kaiser energy",
        "envelope_burstiness": "dimensionless Hilbert-envelope burstiness",
        "envelope_hjorth": "Hjorth parameters of the amplitude envelope",
    }
    for name in VALID_FEATURES:
        descriptions.setdefault(name, f"broadband facial ExG {name}")
    return descriptions
