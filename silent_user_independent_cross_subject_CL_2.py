# -*- coding: utf-8 -*-
"""Corrected LOSO curriculum-learning analysis for MxG silent speech.

The script implements participant-independent evaluation and participant-
specific calibration while enforcing the following separation:

* The LOSO test participant is excluded from source training and validation.
* Calibration trials are selected in nested class-wise order and removed from
  that condition's final test set.
* Target test data are evaluated exactly once, after model selection.
* The checkpoint is selected using source-validation accuracy only.
* Preprocessing statistics are fitted on source-training plus calibration data.
* Curriculum state, model initialization, and random generators are reset for
  every participant x calibration x seed run.

The default configuration uses the 1-50 Hz cross-subject dataset, resampled
from 2 kHz to 200 Hz, together with five calibration levels, five seeds, and
the reported augmentation parameters. For a single confirmatory seed, change
``seeds`` in ``AnalysisConfig`` to ``(42,)``.
"""

from __future__ import annotations

import math
import os
import pickle
import random
import time
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from scipy.signal import resample_poly
from scipy.stats import linregress
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import LabelEncoder
from torch.amp import GradScaler, autocast
from torch.optim.lr_scheduler import OneCycleLR
from torch.utils.data import DataLoader, Subset, TensorDataset, WeightedRandomSampler
from tqdm import tqdm


# =============================================================================
# Editable configuration (Spyder-friendly)
# =============================================================================


@dataclass(frozen=True)
class AnalysisConfig:
    data_file: Path = Path("derivatives/cross_subject_data50.pkl")
    results_dir: Path = Path(
        "derivatives/calibration_results/corrected_cross_subject_cl"
    )

    # The data file is assumed to have already been filtered to this band.
    frequency_band_hz: tuple[float, float] = (1.0, 50.0)
    input_sampling_rate_hz: int = 2_000
    target_sampling_rate_hz: int = 200

    calibration_trials_per_class: tuple[int, ...] = (0, 5, 10, 15, 20)
    seeds: tuple[int, ...] = (11, 22, 33, 44, 55)
    validation_subject_fraction: float = 0.20

    max_epochs: int = 250
    minimum_epochs: int = 50
    early_stopping_patience: int = 40
    batch_size: int = 128
    evaluation_batch_size: int = 256

    learning_rate: float = 1e-3
    maximum_learning_rate: float = 3e-3
    weight_decay: float = 1e-4
    label_smoothing: float = 0.1

    gaussian_noise_std: float = 0.05
    gaussian_noise_probability: float = 0.50
    channel_dropout_rate: float = 0.10
    channel_dropout_probability: float = 0.30

    curriculum_warmup_epochs: int = 5
    curriculum_minimum_fraction: float = 0.20
    curriculum_maximum_fraction: float = 0.90
    hard_example_weight: float = 1.0

    num_workers: int = 0
    save_model_weights: bool = True
    plot_each_run: bool = True


CONFIG = AnalysisConfig()


PREFERRED_CLASS_ORDER = (
    "Call Mom",
    "Clear Notification",
    "Clear Calendar",
    "Close Camera",
    "Decrease Volume",
    "Increase Volume",
    "Join Meeting",
    "Leave Call",
    "Lock Screen",
    "Mute Microphone",
    "Open Camera",
    "Play Music",
)


# =============================================================================
# Reproducibility and validation helpers
# =============================================================================


def set_seed(seed: int) -> None:
    """Reset Python, NumPy, and PyTorch random state for one independent run."""

    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        torch.backends.cuda.matmul.allow_tf32 = False


def cpu_state_dict(model: nn.Module) -> dict[str, torch.Tensor]:
    """Return an immutable CPU copy of a model checkpoint."""

    return {
        key: value.detach().cpu().clone()
        for key, value in model.state_dict().items()
    }


def count_parameters(model: nn.Module) -> int:
    return int(sum(parameter.numel() for parameter in model.parameters()))


def validate_config(config: AnalysisConfig) -> None:
    if config.input_sampling_rate_hz <= 0 or config.target_sampling_rate_hz <= 0:
        raise ValueError("Sampling rates must be positive.")
    if config.target_sampling_rate_hz > config.input_sampling_rate_hz:
        raise ValueError("This analysis expects downsampling, not upsampling.")
    if config.target_sampling_rate_hz < 2 * config.frequency_band_hz[1]:
        raise ValueError(
            "Target sampling rate violates Nyquist for the configured frequency band."
        )
    if tuple(sorted(set(config.calibration_trials_per_class))) != (
        config.calibration_trials_per_class
    ):
        raise ValueError("Calibration levels must be unique and sorted.")
    if not config.seeds:
        raise ValueError("At least one random seed is required.")
    if not 0.0 < config.validation_subject_fraction < 1.0:
        raise ValueError("validation_subject_fraction must be between 0 and 1.")


def decode_label(value: Any) -> Any:
    if isinstance(value, (bytes, np.bytes_)):
        return value.decode("utf-8")
    return value.item() if isinstance(value, np.generic) else value


def encode_labels_consistently(
    labels_all: list[np.ndarray],
) -> tuple[list[np.ndarray], list[str], LabelEncoder | None]:
    """Use one label mapping for every participant."""

    decoded = [
        np.asarray([decode_label(value) for value in labels], dtype=object)
        for labels in labels_all
    ]
    combined = np.concatenate(decoded)

    preferred_set = set(PREFERRED_CLASS_ORDER)
    observed_set = set(combined.tolist())
    if observed_set == preferred_set:
        mapping = {name: index for index, name in enumerate(PREFERRED_CLASS_ORDER)}
        encoded = [
            np.asarray([mapping[value] for value in labels], dtype=np.int64)
            for labels in decoded
        ]
        return encoded, list(PREFERRED_CLASS_ORDER), None

    encoder = LabelEncoder()
    encoder.fit(combined)
    encoded = [encoder.transform(labels).astype(np.int64) for labels in decoded]
    class_names = [str(decode_label(value)) for value in encoder.classes_]
    return encoded, class_names, encoder


# =============================================================================
# Data loading, resampling, splitting, and standardization
# =============================================================================


def load_dataset(
    config: AnalysisConfig,
) -> tuple[list[np.ndarray], list[np.ndarray], list[str]]:
    """Load the serialized participant arrays and resample without aliasing."""

    if not config.data_file.exists():
        raise FileNotFoundError(
            f"Dataset not found: {config.data_file.resolve()}\n"
            "Set CONFIG.data_file to the correct preprocessed dataset."
        )

    with config.data_file.open("rb") as file_handle:
        data = pickle.load(file_handle)

    if "trials_all" not in data or "labels_all" not in data:
        raise KeyError("The data file must contain 'trials_all' and 'labels_all'.")

    raw_trials = data["trials_all"]
    raw_labels = data["labels_all"]
    if len(raw_trials) != len(raw_labels) or len(raw_trials) < 3:
        raise ValueError("Participant trial and label lists are inconsistent.")

    gcd = math.gcd(
        int(config.input_sampling_rate_hz),
        int(config.target_sampling_rate_hz),
    )
    up = config.target_sampling_rate_hz // gcd
    down = config.input_sampling_rate_hz // gcd

    trials_all: list[np.ndarray] = []
    labels_checked: list[np.ndarray] = []
    expected_channels: int | None = None

    for participant_index, (trials, labels) in enumerate(
        zip(raw_trials, raw_labels),
        start=1,
    ):
        trials = np.asarray(trials, dtype=np.float32)
        labels = np.asarray(labels)
        if trials.ndim != 3:
            raise ValueError(
                f"Participant {participant_index}: expected [trials, channels, time], "
                f"received {trials.shape}."
            )
        if trials.shape[0] != labels.shape[0]:
            raise ValueError(
                f"Participant {participant_index}: {trials.shape[0]} trials but "
                f"{labels.shape[0]} labels."
            )
        if not np.all(np.isfinite(trials)):
            raise ValueError(f"Participant {participant_index} contains non-finite data.")

        if expected_channels is None:
            expected_channels = trials.shape[1]
        elif trials.shape[1] != expected_channels:
            raise ValueError("All participants must have the same channel count.")

        if up != down:
            trials = resample_poly(trials, up=up, down=down, axis=-1).astype(
                np.float32,
                copy=False,
            )

        trials_all.append(np.ascontiguousarray(trials))
        labels_checked.append(labels)

    labels_encoded, class_names, _ = encode_labels_consistently(labels_checked)
    reference_classes = np.arange(len(class_names))

    for participant_index, labels in enumerate(labels_encoded, start=1):
        if not np.array_equal(np.unique(labels), reference_classes):
            raise ValueError(
                f"Participant {participant_index} does not contain every class."
            )

    return trials_all, labels_encoded, class_names


def concatenate_source_participants(
    trials_all: list[np.ndarray],
    labels_all: list[np.ndarray],
    target_participant: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    source_trials = []
    source_labels = []
    source_groups = []

    for participant_index, (trials, labels) in enumerate(
        zip(trials_all, labels_all)
    ):
        if participant_index == target_participant:
            continue
        source_trials.append(trials)
        source_labels.append(labels)
        source_groups.append(
            np.full(labels.shape[0], participant_index, dtype=np.int64)
        )

    return (
        np.concatenate(source_trials, axis=0),
        np.concatenate(source_labels, axis=0),
        np.concatenate(source_groups, axis=0),
    )


def split_source_by_participant(
    X: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    validation_fraction: float,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Hold out complete source participants for checkpoint selection."""

    splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=validation_fraction,
        random_state=seed,
    )
    train_indices, validation_indices = next(splitter.split(X, y, groups))
    validation_subjects = np.unique(groups[validation_indices])

    train_classes = np.unique(y[train_indices])
    validation_classes = np.unique(y[validation_indices])
    all_classes = np.unique(y)
    if not np.array_equal(train_classes, all_classes):
        raise ValueError("Source-training split is missing one or more classes.")
    if not np.array_equal(validation_classes, all_classes):
        raise ValueError("Source-validation split is missing one or more classes.")

    return (
        X[train_indices],
        y[train_indices],
        X[validation_indices],
        y[validation_indices],
        validation_subjects,
    )


def make_nested_calibration_order(
    labels: np.ndarray,
    num_classes: int,
    seed: int,
) -> dict[int, np.ndarray]:
    """Generate one class-wise order whose prefixes define every condition."""

    rng = np.random.default_rng(seed)
    order: dict[int, np.ndarray] = {}
    for class_index in range(num_classes):
        indices = np.flatnonzero(labels == class_index)
        order[class_index] = rng.permutation(indices)
    return order


def calibration_and_test_indices(
    labels: np.ndarray,
    class_order: dict[int, np.ndarray],
    trials_per_class: int,
) -> tuple[np.ndarray, np.ndarray]:
    calibration_parts = []
    for class_index, ordered_indices in class_order.items():
        if trials_per_class >= ordered_indices.size:
            raise ValueError(
                f"Calibration={trials_per_class} would leave no class-{class_index} "
                "trials for final testing."
            )
        calibration_parts.append(ordered_indices[:trials_per_class])

    if trials_per_class == 0:
        calibration_indices = np.empty(0, dtype=np.int64)
    else:
        calibration_indices = np.sort(np.concatenate(calibration_parts)).astype(
            np.int64
        )

    test_indices = np.setdiff1d(
        np.arange(labels.shape[0], dtype=np.int64),
        calibration_indices,
        assume_unique=True,
    )
    if np.intersect1d(calibration_indices, test_indices).size:
        raise RuntimeError("Calibration and test indices overlap.")
    return calibration_indices, test_indices


class ChannelStandardizer:
    """Z-score each channel using training trials and time samples only."""

    def __init__(self, epsilon: float = 1e-8):
        self.epsilon = epsilon
        self.mean_: np.ndarray | None = None
        self.std_: np.ndarray | None = None

    def fit(self, X: np.ndarray) -> "ChannelStandardizer":
        self.mean_ = X.mean(
            axis=(0, 2), keepdims=True, dtype=np.float64
        ).astype(np.float32)
        self.std_ = X.std(
            axis=(0, 2), keepdims=True, dtype=np.float64
        ).astype(np.float32)
        self.std_ = np.maximum(self.std_, self.epsilon).astype(np.float32)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        if self.mean_ is None or self.std_ is None:
            raise RuntimeError("ChannelStandardizer must be fitted before transform.")
        return ((X - self.mean_) / self.std_).astype(np.float32)

    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        return self.fit(X).transform(X)


# =============================================================================
# Augmentation
# =============================================================================


def apply_gaussian_noise(
    x: torch.Tensor,
    standard_deviation: float,
    probability: float,
) -> torch.Tensor:
    """Apply Gaussian noise independently to selected trials in a batch."""

    if probability <= 0.0 or standard_deviation <= 0.0:
        return x
    trial_mask = (
        torch.rand(x.shape[0], 1, 1, device=x.device, dtype=x.dtype) < probability
    )
    noise = torch.randn_like(x) * standard_deviation
    return torch.where(trial_mask, x + noise, x)


def apply_channel_dropout(
    x: torch.Tensor,
    dropout_rate: float,
    probability: float,
) -> torch.Tensor:
    """Zero random channels independently for selected trials."""

    if probability <= 0.0 or dropout_rate <= 0.0:
        return x

    apply_to_trial = torch.rand(
        x.shape[0], 1, 1, device=x.device, dtype=x.dtype
    ) < probability
    keep_channels = torch.rand(
        x.shape[0], x.shape[1], 1, device=x.device, dtype=x.dtype
    ) >= dropout_rate
    augmented = x * keep_channels.to(dtype=x.dtype)
    return torch.where(apply_to_trial, augmented, x)


# =============================================================================
# Model
# =============================================================================


class DepthwiseSeparableConv(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int):
        super().__init__()
        self.depthwise = nn.Conv1d(
            in_channels,
            in_channels,
            kernel_size,
            padding=kernel_size // 2,
            groups=in_channels,
            bias=False,
        )
        self.pointwise = nn.Conv1d(in_channels, out_channels, 1, bias=False)
        self.batch_norm = nn.BatchNorm1d(out_channels)
        self.activation = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.depthwise(x)
        x = self.pointwise(x)
        x = self.batch_norm(x)
        return self.activation(x)


class SqueezeExcitation(nn.Module):
    def __init__(self, channels: int, reduction: int = 8):
        super().__init__()
        hidden_channels = max(1, channels // reduction)
        self.fully_connected = nn.Sequential(
            nn.Linear(channels, hidden_channels),
            nn.GELU(),
            nn.Linear(hidden_channels, channels),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size, channels, _ = x.shape
        weights = F.adaptive_avg_pool1d(x, 1).reshape(batch_size, channels)
        weights = self.fully_connected(weights).reshape(batch_size, channels, 1)
        return x * weights


class MultiScaleAttention(nn.Module):
    """Shared-QKV temporal attention evaluated at three temporal scales."""

    def __init__(self, channels: int, scales: tuple[int, ...] = (1, 2, 4)):
        super().__init__()
        self.channels = channels
        self.scales = scales
        self.query = nn.Linear(channels, channels)
        self.key = nn.Linear(channels, channels)
        self.value = nn.Linear(channels, channels)

    def _scaled_dot_product_attention(self, x: torch.Tensor) -> torch.Tensor:
        query = self.query(x)
        key = self.key(x)
        value = self.value(x)
        scores = torch.bmm(query, key.transpose(1, 2)) / math.sqrt(self.channels)
        # Normalize across key positions for every query position.
        attention = torch.softmax(scores, dim=-1)
        return torch.bmm(attention, value)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        target_length = x.shape[1]
        scale_outputs = []

        for scale in self.scales:
            if scale == 1:
                scaled = x
            else:
                scaled = F.avg_pool1d(
                    x.transpose(1, 2),
                    kernel_size=scale,
                    stride=scale,
                    ceil_mode=True,
                ).transpose(1, 2)

            attended = self._scaled_dot_product_attention(scaled)
            if attended.shape[1] != target_length:
                attended = F.interpolate(
                    attended.transpose(1, 2),
                    size=target_length,
                    mode="linear",
                    align_corners=False,
                ).transpose(1, 2)
            scale_outputs.append(attended)

        return torch.stack(scale_outputs, dim=0).mean(dim=0)


class MxG2SilentSpeech(nn.Module):
    def __init__(self, input_channels: int, num_classes: int):
        super().__init__()
        self.input_conv = nn.Sequential(
            nn.Conv1d(input_channels, 64, 15, padding=7, bias=False),
            nn.BatchNorm1d(64),
            nn.GELU(),
        )
        self.input_pool = nn.AvgPool1d(4)
        self.input_projection = nn.Sequential(
            nn.Conv1d(64, 64, 1, bias=False),
            nn.BatchNorm1d(64),
        )
        self.depthwise_block_1 = nn.Sequential(
            DepthwiseSeparableConv(64, 128, 15),
            SqueezeExcitation(128, reduction=8),
            nn.MaxPool1d(2),
        )
        self.depthwise_block_2 = nn.Sequential(
            DepthwiseSeparableConv(128, 256, 9),
            SqueezeExcitation(256, reduction=8),
            nn.AdaptiveAvgPool1d(25),
        )
        self.attention = MultiScaleAttention(256, scales=(1, 2, 4))
        self.classifier = nn.Sequential(
            nn.utils.spectral_norm(nn.Linear(256, 512)),
            nn.LayerNorm(512),
            nn.GELU(),
            nn.Dropout(0.5),
            nn.Linear(512, num_classes),
        )
        self._initialize_weights()

    def _initialize_weights(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.Conv1d):
                mode = "fan_out" if module.groups == 1 else "fan_in"
                nn.init.kaiming_normal_(
                    module.weight,
                    mode=mode,
                    nonlinearity="relu",
                )
            elif isinstance(module, nn.Linear):
                weight = getattr(module, "weight_orig", module.weight)
                nn.init.xavier_normal_(weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, (nn.BatchNorm1d, nn.LayerNorm)):
                if module.weight is not None:
                    nn.init.ones_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = self.input_pool(self.input_conv(x))
        x = self.input_projection(identity) + identity
        x = self.depthwise_block_1(x)
        x = self.depthwise_block_2(x)
        x = x.transpose(1, 2)
        x = self.attention(x)
        x = x.mean(dim=1)
        return self.classifier(x)


class LabelSmoothingCrossEntropy(nn.Module):
    def __init__(self, smoothing: float = 0.1):
        super().__init__()
        if not 0.0 <= smoothing < 1.0:
            raise ValueError("smoothing must be in [0, 1).")
        self.smoothing = smoothing

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        log_probabilities = F.log_softmax(logits, dim=-1)
        negative_log_likelihood = -log_probabilities.gather(
            dim=-1,
            index=targets.unsqueeze(1),
        ).squeeze(1)
        smooth_loss = -log_probabilities.mean(dim=-1)
        return (
            (1.0 - self.smoothing) * negative_log_likelihood
            + self.smoothing * smooth_loss
        ).mean()


# =============================================================================
# Curriculum scheduling and sampling
# =============================================================================


class CurriculumScheduler:
    """Self-paced source-data schedule reset for every independent run."""

    def __init__(
        self,
        minimum_fraction: float,
        maximum_fraction: float,
        warmup_epochs: int,
        max_epochs: int,
    ):
        self.minimum_fraction = minimum_fraction
        self.maximum_fraction = maximum_fraction
        self.warmup_epochs = warmup_epochs
        self.max_epochs = max_epochs
        self.validation_history: list[float] = []

    def update(self, validation_accuracy: float) -> None:
        self.validation_history.append(float(validation_accuracy))

    def source_fraction(self, epoch: int) -> float:
        if epoch < self.warmup_epochs:
            return 1.0

        curriculum_epochs = max(1, self.max_epochs - self.warmup_epochs)
        progress = (epoch - self.warmup_epochs) / curriculum_epochs
        ramp_progress = min(max(progress / 0.70, 0.0), 1.0)
        fraction = self.minimum_fraction + (
            self.maximum_fraction - self.minimum_fraction
        ) * ramp_progress

        if len(self.validation_history) >= 5:
            recent = np.asarray(self.validation_history[-5:], dtype=float)
            trend = float(linregress(np.arange(5), recent).slope)
            if recent.mean() < 0.40 and trend < 0.0:
                fraction -= 0.05
            elif recent.mean() > 0.70 and trend > 0.0:
                fraction += 0.05

        return float(
            np.clip(
                fraction,
                self.minimum_fraction,
                self.maximum_fraction,
            )
        )


def compute_true_class_difficulty(
    model: nn.Module,
    dataset: TensorDataset,
    device: torch.device,
    batch_size: int,
    use_amp: bool,
) -> np.ndarray:
    """Difficulty is 1 minus the probability assigned to the correct class."""

    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=device.type == "cuda",
    )
    difficulties = []
    model.eval()
    with torch.inference_mode():
        for batch_x, batch_y in loader:
            batch_x = batch_x.to(device, non_blocking=True)
            batch_y = batch_y.to(device, non_blocking=True)
            with autocast(
                device_type=device.type,
                dtype=torch.float16,
                enabled=use_amp,
            ):
                probabilities = torch.softmax(model(batch_x), dim=1)
            true_probabilities = probabilities.gather(1, batch_y[:, None]).squeeze(1)
            difficulties.append((1.0 - true_probabilities).float().cpu().numpy())
    return np.concatenate(difficulties)


def make_curriculum_loader(
    dataset: TensorDataset,
    labels: np.ndarray,
    calibration_mask: np.ndarray,
    difficulties: np.ndarray,
    source_fraction: float,
    config: AnalysisConfig,
    seed: int,
) -> tuple[DataLoader, int]:
    """Select easy source trials, retain calibration trials, and weight difficulty."""

    source_indices = np.flatnonzero(~calibration_mask)
    calibration_indices = np.flatnonzero(calibration_mask)

    number_source = max(1, int(math.ceil(source_fraction * source_indices.size)))
    # lexsort makes tied difficulties deterministic by using the original index.
    ordered_source = source_indices[
        np.lexsort((source_indices, difficulties[source_indices]))
    ]
    selected_source = ordered_source[:number_source]
    eligible_indices = np.concatenate([selected_source, calibration_indices])

    eligible_difficulty = difficulties[eligible_indices]
    difficulty_range = float(np.ptp(eligible_difficulty))
    if difficulty_range > 0:
        normalized_difficulty = (
            eligible_difficulty - eligible_difficulty.min()
        ) / difficulty_range
    else:
        normalized_difficulty = np.zeros_like(eligible_difficulty)

    weights = 1.0 + config.hard_example_weight * normalized_difficulty

    # Class balancing is determined from the currently eligible training subset.
    eligible_labels = labels[eligible_indices]
    class_counts = np.bincount(eligible_labels, minlength=int(labels.max()) + 1)
    nonzero_counts = class_counts[class_counts > 0]
    mean_count = float(nonzero_counts.mean())
    class_weights = np.ones_like(class_counts, dtype=float)
    class_weights[class_counts > 0] = mean_count / class_counts[class_counts > 0]
    weights *= class_weights[eligible_labels]

    subset = Subset(dataset, eligible_indices.tolist())
    generator = torch.Generator()
    generator.manual_seed(seed)
    sampler = WeightedRandomSampler(
        weights=torch.as_tensor(weights, dtype=torch.double),
        num_samples=len(eligible_indices),
        replacement=True,
        generator=generator,
    )
    loader = DataLoader(
        subset,
        batch_size=config.batch_size,
        sampler=sampler,
        num_workers=config.num_workers,
        pin_memory=torch.cuda.is_available(),
    )
    return loader, len(eligible_indices)


# =============================================================================
# Training and evaluation
# =============================================================================


def evaluate_model(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    criterion: nn.Module,
    num_classes: int,
    use_amp: bool,
) -> dict[str, Any]:
    model.eval()
    predictions: list[np.ndarray] = []
    targets: list[np.ndarray] = []
    total_loss = 0.0

    with torch.inference_mode():
        for batch_x, batch_y in loader:
            batch_x = batch_x.to(device, non_blocking=True)
            batch_y = batch_y.to(device, non_blocking=True)
            with autocast(
                device_type=device.type,
                dtype=torch.float16,
                enabled=use_amp,
            ):
                logits = model(batch_x)
                loss = criterion(logits, batch_y)
            total_loss += float(loss.item()) * batch_x.shape[0]
            predictions.append(logits.argmax(dim=1).cpu().numpy())
            targets.append(batch_y.cpu().numpy())

    y_pred = np.concatenate(predictions)
    y_true = np.concatenate(targets)
    return {
        "loss": total_loss / len(loader.dataset),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro")),
        "predictions": y_pred,
        "targets": y_true,
        "confusion_matrix": confusion_matrix(
            y_true,
            y_pred,
            labels=np.arange(num_classes),
        ),
    }


def train_one_run(
    X_train: np.ndarray,
    y_train: np.ndarray,
    calibration_mask: np.ndarray,
    X_validation: np.ndarray,
    y_validation: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    num_classes: int,
    run_seed: int,
    config: AnalysisConfig,
    device: torch.device,
) -> tuple[dict[str, Any], dict[str, torch.Tensor]]:
    """Train one independent run and touch the test set only after selection."""

    set_seed(run_seed)
    use_amp = device.type == "cuda"

    scaler = ChannelStandardizer()
    X_train_scaled = scaler.fit_transform(X_train)
    X_validation_scaled = scaler.transform(X_validation)
    X_test_scaled = scaler.transform(X_test)

    train_dataset = TensorDataset(
        torch.from_numpy(X_train_scaled),
        torch.from_numpy(y_train.astype(np.int64)),
    )
    validation_dataset = TensorDataset(
        torch.from_numpy(X_validation_scaled),
        torch.from_numpy(y_validation.astype(np.int64)),
    )
    test_dataset = TensorDataset(
        torch.from_numpy(X_test_scaled),
        torch.from_numpy(y_test.astype(np.int64)),
    )
    validation_loader = DataLoader(
        validation_dataset,
        batch_size=config.evaluation_batch_size,
        shuffle=False,
        num_workers=config.num_workers,
        pin_memory=use_amp,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=config.evaluation_batch_size,
        shuffle=False,
        num_workers=config.num_workers,
        pin_memory=use_amp,
    )

    model = MxG2SilentSpeech(
        input_channels=X_train.shape[1],
        num_classes=num_classes,
    ).to(device)
    criterion = LabelSmoothingCrossEntropy(config.label_smoothing)
    optimizer = optim.AdamW(
        model.parameters(),
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
    )
    learning_rate_scheduler = OneCycleLR(
        optimizer,
        max_lr=config.maximum_learning_rate,
        total_steps=config.max_epochs,
        pct_start=0.30,
    )
    gradient_scaler = GradScaler("cuda", enabled=use_amp)
    curriculum = CurriculumScheduler(
        minimum_fraction=config.curriculum_minimum_fraction,
        maximum_fraction=config.curriculum_maximum_fraction,
        warmup_epochs=config.curriculum_warmup_epochs,
        max_epochs=config.max_epochs,
    )

    # Uniform difficulty during warmup; then update from true-class confidence.
    difficulties = np.ones(y_train.shape[0], dtype=np.float64)
    history: dict[str, list[Any]] = defaultdict(list)
    best_validation_accuracy = -np.inf
    best_epoch = -1
    best_model_state: dict[str, torch.Tensor] | None = None
    epochs_without_improvement = 0

    for epoch in tqdm(range(config.max_epochs), leave=False):
        source_fraction = curriculum.source_fraction(epoch)
        train_loader, number_eligible = make_curriculum_loader(
            dataset=train_dataset,
            labels=y_train,
            calibration_mask=calibration_mask,
            difficulties=difficulties,
            source_fraction=source_fraction,
            config=config,
            seed=run_seed + epoch,
        )

        model.train()
        total_loss = 0.0
        total_correct = 0
        total_seen = 0

        for batch_x, batch_y in train_loader:
            batch_x = batch_x.to(device, non_blocking=True)
            batch_y = batch_y.to(device, non_blocking=True)
            batch_x = apply_gaussian_noise(
                batch_x,
                config.gaussian_noise_std,
                config.gaussian_noise_probability,
            )
            batch_x = apply_channel_dropout(
                batch_x,
                config.channel_dropout_rate,
                config.channel_dropout_probability,
            )

            optimizer.zero_grad(set_to_none=True)
            with autocast(
                device_type=device.type,
                dtype=torch.float16,
                enabled=use_amp,
            ):
                logits = model(batch_x)
                loss = criterion(logits, batch_y)

            gradient_scaler.scale(loss).backward()
            gradient_scaler.step(optimizer)
            gradient_scaler.update()

            batch_size = batch_y.shape[0]
            total_loss += float(loss.item()) * batch_size
            total_correct += int((logits.argmax(dim=1) == batch_y).sum().item())
            total_seen += batch_size

        validation_metrics = evaluate_model(
            model,
            validation_loader,
            device,
            criterion,
            num_classes,
            use_amp,
        )
        curriculum.update(validation_metrics["accuracy"])
        learning_rate_scheduler.step()

        # This update uses the correct-class probability, so confidently wrong
        # trials remain difficult rather than being misclassified as easy.
        difficulties = compute_true_class_difficulty(
            model,
            train_dataset,
            device,
            config.evaluation_batch_size,
            use_amp,
        )

        history["epoch"].append(epoch + 1)
        history["train_loss"].append(total_loss / max(total_seen, 1))
        history["train_accuracy"].append(total_correct / max(total_seen, 1))
        history["validation_loss"].append(validation_metrics["loss"])
        history["validation_accuracy"].append(validation_metrics["accuracy"])
        history["validation_balanced_accuracy"].append(
            validation_metrics["balanced_accuracy"]
        )
        history["validation_macro_f1"].append(validation_metrics["macro_f1"])
        history["source_fraction"].append(source_fraction)
        history["eligible_training_samples"].append(number_eligible)
        history["learning_rate"].append(optimizer.param_groups[0]["lr"])

        if validation_metrics["accuracy"] > best_validation_accuracy:
            best_validation_accuracy = validation_metrics["accuracy"]
            best_epoch = epoch + 1
            best_model_state = cpu_state_dict(model)
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1

        if (
            epoch + 1 >= config.minimum_epochs
            and epochs_without_improvement >= config.early_stopping_patience
        ):
            break

    if best_model_state is None:
        raise RuntimeError("Training ended without a valid validation checkpoint.")

    model.load_state_dict(best_model_state)
    model.to(device)
    final_test_metrics = evaluate_model(
        model,
        test_loader,
        device,
        criterion,
        num_classes,
        use_amp,
    )

    result = {
        "best_epoch": best_epoch,
        "epochs_completed": len(history["epoch"]),
        "early_stopped": len(history["epoch"]) < config.max_epochs,
        "best_validation_accuracy": float(best_validation_accuracy),
        "test_accuracy": final_test_metrics["accuracy"],
        "test_balanced_accuracy": final_test_metrics["balanced_accuracy"],
        "test_macro_f1": final_test_metrics["macro_f1"],
        "test_loss": final_test_metrics["loss"],
        "test_predictions": final_test_metrics["predictions"],
        "test_targets": final_test_metrics["targets"],
        "test_confusion_matrix": final_test_metrics["confusion_matrix"],
        "history": dict(history),
        "model_parameters": count_parameters(model),
        "scaler_mean": scaler.mean_,
        "scaler_std": scaler.std_,
    }
    return result, best_model_state


# =============================================================================
# Saving and plotting
# =============================================================================


def safe_normalize_confusion_matrix(matrix: np.ndarray) -> np.ndarray:
    row_sums = matrix.sum(axis=1, keepdims=True)
    return np.divide(
        matrix,
        row_sums,
        out=np.zeros_like(matrix, dtype=float),
        where=row_sums != 0,
    )


def plot_learning_curves(history: dict[str, list[Any]], output_file: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    axes[0].plot(history["epoch"], history["train_accuracy"], label="Training")
    axes[0].plot(
        history["epoch"],
        history["validation_accuracy"],
        label="Source validation",
    )
    axes[0].set(xlabel="Epoch", ylabel="Accuracy", ylim=(0, 1))
    axes[0].legend()
    axes[0].grid(alpha=0.25)

    axes[1].plot(history["epoch"], history["train_loss"], label="Training")
    axes[1].plot(
        history["epoch"],
        history["validation_loss"],
        label="Source validation",
    )
    axes[1].set(xlabel="Epoch", ylabel="Loss")
    axes[1].legend()
    axes[1].grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(output_file, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_confusion_matrix(
    matrix: np.ndarray,
    class_names: list[str],
    accuracy: float,
    output_file: Path,
) -> None:
    normalized = safe_normalize_confusion_matrix(matrix)
    figure_width = max(12, 0.9 * len(class_names))
    fig, ax = plt.subplots(figsize=(figure_width, 10))
    sns.heatmap(
        normalized,
        annot=True,
        fmt=".2f",
        cmap="Blues",
        vmin=0,
        vmax=1,
        square=True,
        xticklabels=class_names,
        yticklabels=class_names,
        cbar_kws={"label": "Classification accuracy", "shrink": 0.75},
        ax=ax,
    )
    ax.set_title(f"Held-out participant | Accuracy = {accuracy * 100:.1f}%")
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")
    ax.tick_params(axis="x", rotation=45)
    ax.tick_params(axis="y", rotation=0)
    fig.tight_layout()
    fig.savefig(output_file, dpi=300, bbox_inches="tight")
    plt.close(fig)


def config_to_serializable_dict(config: AnalysisConfig) -> dict[str, Any]:
    output = asdict(config)
    output["data_file"] = str(config.data_file)
    output["results_dir"] = str(config.results_dir)
    return output


def save_run(
    run_result: dict[str, Any],
    model_state: dict[str, torch.Tensor],
    output_dir: Path,
    class_names: list[str],
    config: AnalysisConfig,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "results.pkl").open("wb") as file_handle:
        pickle.dump(run_result, file_handle, protocol=pickle.HIGHEST_PROTOCOL)

    if config.save_model_weights:
        torch.save(model_state, output_dir / "best_model.pth")

    if config.plot_each_run:
        plot_learning_curves(
            run_result["history"],
            output_dir / "learning_curves.png",
        )
        plot_confusion_matrix(
            run_result["test_confusion_matrix"],
            class_names,
            run_result["test_accuracy"],
            output_dir / "test_confusion_matrix.png",
        )


def save_summary(
    all_results: list[dict[str, Any]],
    config: AnalysisConfig,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    rows = []
    for result in all_results:
        rows.append(
            {
                "seed": result["seed"],
                "participant": result["test_participant"],
                "calibration_trials_per_class": result[
                    "calibration_trials_per_class"
                ],
                "test_accuracy": result["test_accuracy"],
                "test_balanced_accuracy": result["test_balanced_accuracy"],
                "test_macro_f1": result["test_macro_f1"],
                "best_validation_accuracy": result["best_validation_accuracy"],
                "best_epoch": result["best_epoch"],
                "epochs_completed": result["epochs_completed"],
                "number_calibration_trials": result["number_calibration_trials"],
                "number_test_trials": result["number_test_trials"],
                "runtime_seconds": result["runtime_seconds"],
            }
        )

    run_table = pd.DataFrame(rows).sort_values(
        ["calibration_trials_per_class", "participant", "seed"]
    )
    metric_columns = [
        "test_accuracy",
        "test_balanced_accuracy",
        "test_macro_f1",
    ]
    participant_table = (
        run_table.groupby(
            ["participant", "calibration_trials_per_class"],
            as_index=False,
        )[metric_columns]
        .mean()
        .rename(
            columns={column: f"mean_across_seeds_{column}" for column in metric_columns}
        )
    )

    grouped_rows = []
    for calibration_level, group in participant_table.groupby(
        "calibration_trials_per_class"
    ):
        row: dict[str, Any] = {
            "calibration_trials_per_class": calibration_level,
            "number_participants": group["participant"].nunique(),
            "number_seeds": len(config.seeds),
        }
        for metric in metric_columns:
            column = f"mean_across_seeds_{metric}"
            values = group[column].to_numpy(dtype=float)
            row[f"mean_{metric}"] = values.mean()
            row[f"population_sd_{metric}"] = values.std(ddof=0)
            row[f"sample_sd_{metric}"] = (
                values.std(ddof=1) if values.size > 1 else np.nan
            )
        grouped_rows.append(row)

    group_table = pd.DataFrame(grouped_rows).sort_values(
        "calibration_trials_per_class"
    )

    config.results_dir.mkdir(parents=True, exist_ok=True)
    run_table.to_csv(config.results_dir / "all_run_metrics.csv", index=False)
    participant_table.to_csv(
        config.results_dir / "participant_metrics_averaged_across_seeds.csv",
        index=False,
    )
    group_table.to_csv(config.results_dir / "group_summary.csv", index=False)

    fig, ax = plt.subplots(figsize=(9, 6))
    ax.errorbar(
        group_table["calibration_trials_per_class"],
        group_table["mean_test_accuracy"],
        yerr=group_table["population_sd_test_accuracy"],
        marker="o",
        capsize=5,
        linewidth=2,
    )
    ax.set(
        xlabel="Calibration trials per command",
        ylabel="Held-out test accuracy",
        ylim=(0, 1),
        title="Participant-specific calibration",
    )
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(
        config.results_dir / "calibration_accuracy_summary.png",
        dpi=300,
        bbox_inches="tight",
    )
    plt.close(fig)
    return run_table, participant_table, group_table


# =============================================================================
# Complete LOSO analysis
# =============================================================================


def run_analysis(config: AnalysisConfig = CONFIG) -> list[dict[str, Any]]:
    validate_config(config)
    config.results_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    trials_all, labels_all, class_names = load_dataset(config)
    num_participants = len(trials_all)
    num_classes = len(class_names)
    maximum_calibration = max(config.calibration_trials_per_class)

    for participant_index, labels in enumerate(labels_all, start=1):
        counts = np.bincount(labels, minlength=num_classes)
        if counts.min() <= maximum_calibration:
            raise ValueError(
                f"Participant {participant_index} has only {counts.min()} trials in "
                f"its smallest class; calibration={maximum_calibration} would leave "
                "no test trials."
            )

    all_results: list[dict[str, Any]] = []
    total_runs = (
        num_participants
        * len(config.seeds)
        * len(config.calibration_trials_per_class)
    )
    run_counter = 0

    for seed in config.seeds:
        for test_participant_index in range(num_participants):
            X_source, y_source, source_groups = concatenate_source_participants(
                trials_all,
                labels_all,
                target_participant=test_participant_index,
            )
            split_seed = seed + 10_000 * (test_participant_index + 1)
            (
                X_source_train,
                y_source_train,
                X_source_validation,
                y_source_validation,
                validation_subjects,
            ) = split_source_by_participant(
                X_source,
                y_source,
                source_groups,
                config.validation_subject_fraction,
                split_seed,
            )

            X_target = trials_all[test_participant_index]
            y_target = labels_all[test_participant_index]
            calibration_order = make_nested_calibration_order(
                y_target,
                num_classes,
                seed=split_seed + 1,
            )

            for calibration_trials in config.calibration_trials_per_class:
                run_counter += 1
                print(
                    f"\nRun {run_counter}/{total_runs}: seed={seed}, "
                    f"participant={test_participant_index + 1}, "
                    f"calibration={calibration_trials}/class"
                )
                start_time = time.perf_counter()

                calibration_indices, test_indices = calibration_and_test_indices(
                    y_target,
                    calibration_order,
                    calibration_trials,
                )
                X_calibration = X_target[calibration_indices]
                y_calibration = y_target[calibration_indices]

                if calibration_indices.size:
                    X_train = np.concatenate(
                        [X_source_train, X_calibration],
                        axis=0,
                    )
                    y_train = np.concatenate(
                        [y_source_train, y_calibration],
                        axis=0,
                    )
                else:
                    X_train = X_source_train.copy()
                    y_train = y_source_train.copy()

                calibration_mask = np.zeros(y_train.shape[0], dtype=bool)
                if calibration_indices.size:
                    calibration_mask[-calibration_indices.size :] = True

                run_seed = seed + 100_000 * (test_participant_index + 1)
                run_result, model_state = train_one_run(
                    X_train=X_train,
                    y_train=y_train,
                    calibration_mask=calibration_mask,
                    X_validation=X_source_validation,
                    y_validation=y_source_validation,
                    X_test=X_target[test_indices],
                    y_test=y_target[test_indices],
                    num_classes=num_classes,
                    run_seed=run_seed,
                    config=config,
                    device=device,
                )

                run_result.update(
                    {
                        "seed": seed,
                        "run_seed": run_seed,
                        "test_participant": test_participant_index + 1,
                        "calibration_trials_per_class": calibration_trials,
                        "calibration_indices": calibration_indices,
                        "test_indices": test_indices,
                        "number_calibration_trials": int(calibration_indices.size),
                        "number_test_trials": int(test_indices.size),
                        "source_validation_participants_zero_based": validation_subjects,
                        "class_names": class_names,
                        "config": config_to_serializable_dict(config),
                        "runtime_seconds": float(time.perf_counter() - start_time),
                    }
                )

                output_dir = (
                    config.results_dir
                    / f"seed_{seed}"
                    / f"subject_{test_participant_index + 1}"
                    / f"cal_{calibration_trials}"
                )
                save_run(
                    run_result,
                    model_state,
                    output_dir,
                    class_names,
                    config,
                )
                all_results.append(run_result)

                print(
                    f"  test accuracy={run_result['test_accuracy']:.4f}, "
                    f"balanced accuracy={run_result['test_balanced_accuracy']:.4f}, "
                    f"macro-F1={run_result['test_macro_f1']:.4f}, "
                    f"best epoch={run_result['best_epoch']}"
                )
                del model_state
                if device.type == "cuda":
                    torch.cuda.empty_cache()

    with (config.results_dir / "all_results.pkl").open("wb") as file_handle:
        pickle.dump(
            {
                "config": config_to_serializable_dict(config),
                "class_names": class_names,
                "results": all_results,
            },
            file_handle,
            protocol=pickle.HIGHEST_PROTOCOL,
        )

    _, _, group_summary = save_summary(all_results, config)
    print("\nGroup summary")
    print(group_summary.to_string(index=False))
    print(f"\nSaved results to: {config.results_dir.resolve()}")
    return all_results


if __name__ == "__main__":
    # Required for reliable execution from Spyder and on Windows.
    run_analysis()
