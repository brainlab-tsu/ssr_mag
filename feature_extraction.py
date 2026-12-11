import numpy as np
from scipy.signal import welch
import warnings


# feature Extraction
def get_csd(data: np.ndarray, window: int, overlap: float, FS: float) -> np.ndarray:
    """
    Compute the cross-spectral density (CSD) of the input data.

    Parameters:
        data (np.ndarray): The input data array of shape (channels, samples).
        window (int): The window size for the CSD computation.
        overlap (float): The overlap between consecutive windows.
        fs (int): The sampling frequency of the input data.

    Returns:
        np.ndarray: The averaged CSD matrix of shape (channels, channels, frequency bins).
    """
    n_channels = data.shape[0]
    step_size = int(window * (1 - overlap))
    csd = []

    for start in range(0, data.shape[-1] - window + 1, step_size):
        segment = data[:, start : start + window]

        fft_data = np.fft.rfft(segment, axis=-1)

        segment_csd = np.empty((n_channels, n_channels, fft_data.shape[1]))
        for i in range(fft_data.shape[1]):
            segment_csd[:, :, i] = np.outer(fft_data[:, i], np.conj(fft_data[:, i])).real

        csd.append(segment_csd)

    csd = np.stack(csd, axis=0)
    csd = np.mean(csd, axis=0)

    return csd


def extract_mpf_features(
    data: np.ndarray,
    window_size: int,
    overlap: float,
    freq_bins: list[float],
    csd_args: dict[str, float],
) -> np.ndarray:
    """
    Extract Mean Power Frequency (MPF) features from the input data.

    Parameters:
        data (np.ndarray): The input data array of shape (channels, samples).
        window_size (int): The window size for feature extraction.
        overlap (float): The overlap between consecutive windows.
        freq_bins (list[float]): The frequency bins for feature extraction.
        csd_args (dict[str, float]): Arguments for the CSD computation.

    Returns:
        np.ndarray: The extracted MPF features.
    """
    n_channels, n_samples = data.shape
    features = []

    step_size = int(window_size * (1 - overlap))

    for start in range(0, n_samples - window_size + 1, step_size):
        csd = get_csd(data[:, start : start + window_size], **csd_args)
        csd = np.abs(csd) ** 2
        freqs = np.fft.rfftfreq(csd_args["window"], d=1 / csd_args["FS"])

        window_feats = np.empty((n_channels, n_channels, len(freq_bins) - 1))
        for i, (bin_start, bin_end) in enumerate(zip(freq_bins[:-1], freq_bins[1:])):
            bin_mask = np.logical_and(freqs >= bin_start, freqs < bin_end)
            if bin_mask.sum() == 0:
                raise ValueError(
                    f"No frequencies found in the range {bin_start}-{bin_end} Hz."
                )

            covs = np.mean(csd[..., bin_mask], axis=-1)

            window_feats[..., i] = covs

        features.append(window_feats)

    features = np.stack(
        features, axis=0
    )  # TO DO: CHeck for Reimanian projection latency time and accuracy
    return np.ravel(features)


def extract_features(trial_data: np.ndarray, feature_name: str) -> np.ndarray:
    """
    Extract features from the trial data based on the specified feature name.

    Parameters:
        trial_data (np.ndarray): The input trial data array of shape (channels, samples).
        feature_name (str): The name of the feature to extract
        ('covar', 'mpf', 'var', 'rms', 'rmsq', 'mav', 'zcr', 'psd').

    Returns:
        np.ndarray: The extracted features.
    """
    if feature_name == "covar":
        if isinstance(trial_data, np.ndarray) and trial_data.ndim == 2:
            cov_matrix = np.cov(trial_data, rowvar=True)
            upper_triangle = cov_matrix[np.triu_indices(cov_matrix.shape[0], k=1)]
            return upper_triangle
        else:
           raise ValueError("trial_data must be a 2D array (channels, samples) for covariance extraction.")

    elif feature_name == "mpf":
        window_size = 1000
        overlap = 0.8
        freq_bins = [
            0,
            62.5,
            125,
            187.5,
            300
        ]  # TO DO: Check for frequency bins only up to 100
        csd_args = {
            "window": 32,
            "overlap": 0.8,
            "FS": 2000,
        }  # TO DO: Optimize overlap and window

        mpf_features = extract_mpf_features(
            trial_data, window_size, overlap, freq_bins, csd_args
        )
        return mpf_features

    else:
        features = []
        for channel_data in trial_data:
            if feature_name == "var":
                feature_value = np.var(channel_data)
            elif feature_name == "rms":
                feature_value = np.sqrt(np.mean(np.square(channel_data)))
            elif feature_name == "rmsq":
                feature_value = np.sqrt(np.mean(np.square(np.square(channel_data))))
            elif feature_name == "mav":
                feature_value = np.mean(np.abs(channel_data))
            elif feature_name == "zcr":
                crossings = np.where(np.diff(np.sign(channel_data)))[0]
                zcr = len(crossings) / len(channel_data)
                feature_value = zcr
            elif feature_name == 'psd':
                f, Pxx = welch(channel_data, 2000, nperseg=2000)
                idx_freq_range = np.where(f <= 300)[0]
                Pxx_range = Pxx[idx_freq_range]
                feature_value = Pxx_range
            else:
                raise ValueError("Invalid feature name")

            features.append(feature_value)

        if feature_name == "psd":
            concatenated_psd = np.concatenate(features, axis=0)
            return concatenated_psd
        else:
            return features