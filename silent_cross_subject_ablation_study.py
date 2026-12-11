#!/usr/bin/env python
"""Original-recipe calibration and ablation study for silent-speech MxG.

The complete-model condition preserves the supplied code's architecture and
training recipe:

* depthwise-separable CNN, squeeze-excitation, and attention with softmax dim=1
* original Kaiming/Xavier initialization
* label-smoothed cross-entropy
* batch-level Gaussian-noise augmentation; channel-dropout probability is zero
* data-driven curriculum equations and hard-example weighted sampling
* AdamW, OneCycleLR, and ReduceLROnPlateau
* batch size 128, validation every epoch, and 250 epochs without early stopping

Computational optimizations do not alter the intended training recipe: CUDA
AMP/TF32, pinned non-blocking transfers, larger inference-only batches, no test
evaluation during training, reusable split manifests, resume, and immediate
result saving.

In Spyder, edit the CONFIGURATION cell and press Run (F5).
"""

from __future__ import annotations

import argparse
import copy
import json
import pickle
import random
import time
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Dict, Sequence

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.stats import linregress
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from torch.amp import GradScaler, autocast
from torch.optim import AdamW
from torch.optim.lr_scheduler import OneCycleLR, ReduceLROnPlateau
from torch.utils.data import (
    DataLoader,
    Subset,
    TensorDataset,
    WeightedRandomSampler,
)


# %% =============================================================================
# SPYDER CONFIGURATION -- EDIT ONLY THIS SECTION
# =============================================================================

USE_COMMAND_LINE_ARGUMENTS = False

SCRIPT_DIR = (
    Path(__file__).resolve().parent
    if "__file__" in globals()
    else Path.cwd()
)

DATA_FILE = SCRIPT_DIR / "data_details" / "cross_subject_data50.pkl"
OUTPUT_DIRECTORY = (
    SCRIPT_DIR
    / "results"
    / "controlled_ablation_original_recipe"
)

# First run: complete model, Subject 1, calibration=15, seed=42, full 250 epochs.
# This is a real reproduction run, not a two-epoch smoke test. Set False after
# confirming that the complete-model result is acceptable.
FULL_MODEL_RECIPE_CHECK = False

SELECTED_VARIANTS = [
    "full",
    "no_augmentation",
    "no_se",
    "no_attention",
]

# Calibration curve used for all retained model variants.
CALIBRATION_TRIALS_PER_CLASS = [0, 5, 10, 15, 20]
RANDOM_SEEDS = [42, 52, 62, 72, 82]

# None means every participant. Indices are zero-based: [0] means Subject 1.
SUBJECT_INDICES = None


# --- Original training recipe: do not change for the matched ablation ---
MAX_EPOCHS = 250
TRAINING_BATCH_SIZE = 128
LEARNING_RATE = 1e-3
MAXIMUM_LEARNING_RATE = 3e-3
WEIGHT_DECAY = 1e-4
LABEL_SMOOTHING = 0.1
ONE_CYCLE_PCT_START = 0.3
PLATEAU_FACTOR = 0.5
PLATEAU_PATIENCE = 10

GAUSSIAN_NOISE_STD = 0.01
GAUSSIAN_NOISE_PROBABILITY = 0.20
CHANNEL_DROPOUT_RATE = 0.10
CHANNEL_DROPOUT_PROBABILITY = 0.00


# --- Computational optimizations that preserve the intended recipe ---
FORCE_CPU = False
FAST_MODE = True
PIN_MEMORY = True
NUM_DATALOADER_WORKERS = 0
VALIDATION_BATCH_SIZE = 1024
CONFIDENCE_BATCH_SIZE = 1024
PROGRESS_EVERY_N_EPOCHS = 25
SAVE_MODEL_WEIGHTS = False
RESUME_COMPLETED_RUNS = True
TEMPORAL_DOWNSAMPLE_FACTOR = 10


# Fixed manifests ensure every model variant uses identical train, validation,
# calibration, and test samples. Keeping these False/42 isolates model-training
# randomness while retaining the original fixed validation split seed.
VALIDATION_SPLIT_SEED = 42
CALIBRATION_SELECTION_SEED = 42
DATA_SPLITS_CHANGE_WITH_RANDOM_SEED = False
USE_NESTED_CALIBRATION_SETS = True


# The supplied script created one curriculum trainer outside the calibration
# loop, causing later calibration conditions to inherit state from earlier
# conditions. False is required for independent, order-invariant ablations.
# True is diagnostic only: it reproduces that state carryover, but not the old
# script's complete RNG stream or non-nested calibration selections. It also
# disables safe resume.
CARRY_CURRICULUM_STATE_BETWEEN_RUNS = False


# %% =============================================================================
# VARIANTS
# =============================================================================


@dataclass(frozen=True)
class Variant:
    name: str
    use_se: bool = True
    use_attention: bool = True
    use_augmentation: bool = True


VARIANTS: Dict[str, Variant] = {
    "full": Variant("full"),
    "no_augmentation": Variant(
        "no_augmentation",
        use_augmentation=False,
    ),
    "no_se": Variant(
        "no_se",
        use_se=False,
    ),
    "no_attention": Variant(
        "no_attention",
        use_attention=False,
    ),
}


# %% =============================================================================
# REPRODUCIBILITY AND ACCELERATION
# =============================================================================


def set_seed(seed: int, fast_mode: bool) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = not fast_mode
        torch.backends.cudnn.benchmark = fast_mode


def configure_acceleration(device: torch.device, fast_mode: bool) -> None:
    if device.type != "cuda":
        return

    torch.backends.cuda.matmul.allow_tf32 = fast_mode
    torch.backends.cudnn.allow_tf32 = fast_mode
    torch.set_float32_matmul_precision(
        "high" if fast_mode else "highest"
    )


def amp_context(device: torch.device):
    return autocast(
        device_type=device.type,
        dtype=torch.float16,
        enabled=device.type == "cuda",
    )


def loader_options(device, num_workers, pin_memory):
    options = {
        "num_workers": num_workers,
        "pin_memory": bool(pin_memory and device.type == "cuda"),
    }

    if num_workers > 0:
        options["persistent_workers"] = True
        options["prefetch_factor"] = 2

    return options


# %% =============================================================================
# ORIGINAL MODEL COMPONENTS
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
        self.pointwise = nn.Conv1d(
            in_channels,
            out_channels,
            1,
            bias=False,
        )
        self.bn = nn.BatchNorm1d(out_channels)
        self.act = nn.GELU()

    def forward(self, x):
        x = self.depthwise(x)
        x = self.pointwise(x)
        x = self.bn(x)
        return self.act(x)


class SqueezeExcitation(nn.Module):
    def __init__(self, channels: int, reduction: int = 8):
        super().__init__()
        hidden = max(1, channels // reduction)
        self.fc = nn.Sequential(
            nn.Linear(channels, hidden),
            nn.GELU(),
            nn.Linear(hidden, channels),
            nn.Sigmoid(),
        )

    def forward(self, x):
        batch_size, channels, _ = x.size()
        weights = F.adaptive_avg_pool1d(x, 1).view(
            batch_size,
            channels,
        )
        weights = self.fc(weights).view(batch_size, channels, 1)
        return x * weights


class OriginalMultiScaleAttention(nn.Module):
    """Exact supplied attention, including softmax over dimension 1."""

    def __init__(self, channels: int):
        super().__init__()
        self.query = nn.Linear(channels, channels)
        self.key = nn.Linear(channels, channels)
        self.value = nn.Linear(channels, channels)
        self.softmax = nn.Softmax(dim=1)

    def forward(self, x):
        query = self.query(x)
        key = self.key(x)
        value = self.value(x)
        attention = torch.bmm(
            query,
            key.transpose(1, 2),
        ) / (x.size(-1) ** 0.5)
        attention = self.softmax(attention)
        return torch.bmm(attention, value)


class OriginalFullArchitecture(nn.Module):
    """Original architecture with SE and attention independently switchable."""

    def __init__(
        self,
        input_channels: int,
        num_classes: int,
        use_se: bool = True,
        use_attention: bool = True,
    ):
        super().__init__()
        self.input_conv = nn.Sequential(
            nn.Conv1d(
                input_channels,
                64,
                15,
                padding=7,
                bias=False,
            ),
            nn.BatchNorm1d(64),
            nn.GELU(),
        )
        self.input_pool = nn.AvgPool1d(4)
        self.input_proj = nn.Sequential(
            nn.Conv1d(64, 64, 1),
            nn.BatchNorm1d(64),
        )

        self.dw_block1 = nn.Sequential(
            DepthwiseSeparableConv(64, 128, 15),
            SqueezeExcitation(128) if use_se else nn.Identity(),
            nn.MaxPool1d(2),
        )
        self.dw_block2 = nn.Sequential(
            DepthwiseSeparableConv(128, 256, 9),
            SqueezeExcitation(256) if use_se else nn.Identity(),
            nn.AdaptiveAvgPool1d(25),
        )
        self.attention = (
            OriginalMultiScaleAttention(256)
            if use_attention
            else nn.Identity()
        )
        self.classifier = nn.Sequential(
            nn.utils.spectral_norm(nn.Linear(256, 512)),
            nn.LayerNorm(512),
            nn.GELU(),
            nn.Dropout(0.5),
            nn.Linear(512, num_classes),
        )

        self._init_weights()

    def _init_weights(self):
        """Exact supplied Kaiming/Xavier initialization logic."""
        for module in self.modules():
            if isinstance(module, nn.Conv1d):
                mode = (
                    "fan_out"
                    if module.groups == 1
                    else "fan_in"
                )
                nn.init.kaiming_normal_(
                    module.weight,
                    mode=mode,
                    nonlinearity="relu",
                )
            elif isinstance(module, nn.Linear):
                nn.init.xavier_normal_(module.weight)
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)
            elif isinstance(
                module,
                (nn.BatchNorm1d, nn.LayerNorm),
            ):
                nn.init.constant_(module.weight, 1)
                nn.init.constant_(module.bias, 0)

    def forward(self, x):
        identity = self.input_pool(self.input_conv(x))
        x = self.input_proj(identity) + identity
        x = self.dw_block1(x)
        x = self.dw_block2(x)
        x = x.permute(0, 2, 1)
        x = self.attention(x)
        x = x.mean(dim=1)
        return self.classifier(x)


class LabelSmoothingCrossEntropy(nn.Module):
    def __init__(self, smoothing: float = 0.1):
        super().__init__()
        self.smoothing = smoothing

    def forward(self, logits, targets):
        confidence = 1.0 - self.smoothing
        log_probabilities = F.log_softmax(logits, dim=-1)
        negative_log_likelihood = -log_probabilities.gather(
            dim=-1,
            index=targets.unsqueeze(1),
        ).squeeze(1)
        smooth_loss = -log_probabilities.mean(dim=-1)
        return (
            confidence * negative_log_likelihood
            + self.smoothing * smooth_loss
        ).mean()


# %% =============================================================================
# ORIGINAL DATA-DRIVEN CURRICULUM
# =============================================================================


class DataDrivenCurriculumTrainer:
    """Original curriculum equations and adaptive difficulty state."""

    def __init__(self, num_subjects: int, num_classes: int):
        self.num_subjects = num_subjects
        self.num_classes = num_classes
        self.subject_metrics = {
            subject: {
                "val_acc_history": [],
                "loss_history": [],
                "class_balance": 1.0,
                "difficulty_factor": 1.0,
                "performance_trend": 0.0,
            }
            for subject in range(num_subjects)
        }

    def update_subject_metrics(
        self,
        subject_idx: int,
        val_acc: float,
        val_loss: float,
        y_true=None,
    ):
        metrics = self.subject_metrics[subject_idx]
        metrics["val_acc_history"].append(val_acc)
        metrics["loss_history"].append(val_loss)

        if y_true is not None:
            _, counts = np.unique(y_true, return_counts=True)
            metrics["class_balance"] = (
                counts.min() / counts.max()
                if len(counts) > 0
                else 1.0
            )

        if len(metrics["val_acc_history"]) >= 5:
            x_values = np.arange(5)
            y_values = metrics["val_acc_history"][-5:]
            metrics["performance_trend"] = linregress(
                x_values,
                y_values,
            ).slope

    def calculate_difficulty(
        self,
        subject_idx: int,
        epoch: int,
        max_epochs: int,
    ) -> float:
        metrics = self.subject_metrics[subject_idx]
        progress = epoch / max_epochs

        if progress < 0.3:
            base_difficulty = 0.2 + 0.5 * (
                progress / 0.3
            )
        elif progress < 0.7:
            base_difficulty = 0.7
        else:
            base_difficulty = 0.9 - 0.2 * (
                (progress - 0.7) / 0.3
            )

        if len(metrics["val_acc_history"]) >= 5:
            recent_accuracy = np.mean(
                metrics["val_acc_history"][-5:]
            )

            if (
                recent_accuracy < 0.4
                and metrics["performance_trend"] < 0
            ):
                metrics["difficulty_factor"] *= 0.9
            elif (
                recent_accuracy > 0.7
                and metrics["performance_trend"] > 0
            ):
                metrics["difficulty_factor"] *= 1.1

            metrics["difficulty_factor"] *= min(
                1.5,
                1.0 / (metrics["class_balance"] + 1e-9),
            )
            metrics["difficulty_factor"] = max(
                0.7,
                min(1.3, metrics["difficulty_factor"]),
            )

        return min(
            max(
                base_difficulty
                * metrics["difficulty_factor"],
                0.2,
            ),
            0.9,
        )


# %% =============================================================================
# DATA AND SPLITS
# =============================================================================


def load_dataset(path: Path, downsample: int):
    with path.open("rb") as file:
        data = pickle.load(file)

    trials_all = [
        np.asarray(
            trials[:, :, ::downsample],
            dtype=np.float32,
        )
        for trials in data["trials_all"]
    ]
    raw_labels = [
        np.asarray(labels).astype(str)
        for labels in data["labels_all"]
    ]

    encoder = LabelEncoder().fit(np.concatenate(raw_labels))
    labels_all = [
        encoder.transform(labels)
        for labels in raw_labels
    ]

    if len(trials_all) != len(labels_all):
        raise ValueError(
            "trials_all and labels_all have different subject counts"
        )

    expected_classes = set(encoder.classes_)
    for subject, labels in enumerate(raw_labels, start=1):
        if set(np.unique(labels)) != expected_classes:
            raise ValueError(
                f"Subject {subject} does not contain the complete class set"
            )

    return trials_all, labels_all, encoder.classes_.tolist()


def make_split_manifest(
    labels_all: Sequence[np.ndarray],
    subject: int,
    calibration_values: Sequence[int],
    validation_seed: int,
    calibration_seed: int,
    nested_calibration: bool,
):
    other_labels = np.concatenate(
        [
            labels
            for index, labels in enumerate(labels_all)
            if index != subject
        ]
    )
    all_other_indices = np.arange(len(other_labels))
    train_indices, validation_indices = train_test_split(
        all_other_indices,
        test_size=0.2,
        stratify=other_labels,
        random_state=validation_seed,
    )

    target_labels = labels_all[subject]
    all_target_indices = np.arange(len(target_labels))
    generator = np.random.default_rng(calibration_seed)
    calibration = {}

    if nested_calibration:
        per_class_order = {
            int(class_index): generator.permutation(
                np.where(target_labels == class_index)[0]
            )
            for class_index in np.unique(target_labels)
        }

    for number_of_trials in sorted(set(calibration_values)):
        selected = []

        for class_index in np.unique(target_labels):
            class_indices = np.where(
                target_labels == class_index
            )[0]
            number_available = min(
                number_of_trials,
                len(class_indices),
            )

            if nested_calibration:
                chosen = per_class_order[int(class_index)][
                    :number_available
                ]
            else:
                chosen = generator.choice(
                    class_indices,
                    size=number_available,
                    replace=False,
                )

            selected.extend(chosen.tolist())

        calibration_indices = np.asarray(
            sorted(selected),
            dtype=int,
        )
        test_indices = np.setdiff1d(
            all_target_indices,
            calibration_indices,
        )
        calibration[str(number_of_trials)] = {
            "calibration_indices": calibration_indices.tolist(),
            "test_indices": test_indices.tolist(),
        }

    return {
        "validation_seed": validation_seed,
        "calibration_seed": calibration_seed,
        "nested_calibration": nested_calibration,
        "train_indices": train_indices.tolist(),
        "validation_indices": validation_indices.tolist(),
        "calibration": calibration,
    }


def scale_data(train, validation, test):
    scaler = StandardScaler()

    def flatten(array):
        return array.transpose(0, 2, 1).reshape(
            -1,
            array.shape[1],
        )

    def restore(array, shape):
        return (
            array.reshape(shape[0], shape[2], shape[1])
            .transpose(0, 2, 1)
            .astype(np.float32)
        )

    scaled_train = restore(
        scaler.fit_transform(flatten(train)),
        train.shape,
    )
    scaled_validation = restore(
        scaler.transform(flatten(validation)),
        validation.shape,
    )
    scaled_test = restore(
        scaler.transform(flatten(test)),
        test.shape,
    )

    return scaled_train, scaled_validation, scaled_test


# %% =============================================================================
# AUGMENTATION AND EVALUATION
# =============================================================================


def apply_gaussian_noise(x, standard_deviation, probability):
    """Original batch-level augmentation decision."""
    if random.random() < probability:
        return x + torch.randn_like(x) * standard_deviation
    return x


def apply_channel_dropout(x, dropout_rate, probability):
    """Original batch-level channel dropout; probability is zero by default."""
    if random.random() < probability:
        number_of_channels = x.shape[1]
        number_to_drop = int(number_of_channels * dropout_rate)

        if number_to_drop > 0:
            mask = torch.ones(
                number_of_channels,
                device=x.device,
                dtype=x.dtype,
            )
            indices = torch.randperm(number_of_channels)[
                :number_to_drop
            ]
            mask[indices] = 0
            return x * mask.view(1, number_of_channels, 1)

    return x


def metrics_from_predictions(targets, predictions, num_classes):
    return {
        "accuracy": float(accuracy_score(targets, predictions)),
        "balanced_accuracy": float(
            balanced_accuracy_score(targets, predictions)
        ),
        "macro_f1": float(
            f1_score(
                targets,
                predictions,
                average="macro",
                zero_division=0,
            )
        ),
        "confusion_matrix": confusion_matrix(
            targets,
            predictions,
            labels=np.arange(num_classes),
        ),
    }


def evaluate_model(model, loader, device, criterion, num_classes):
    model.eval()
    predictions = []
    targets = []
    total_loss = 0.0

    with torch.inference_mode():
        for batch_x, batch_y in loader:
            batch_x = batch_x.to(device, non_blocking=True)
            batch_y = batch_y.to(device, non_blocking=True)

            with amp_context(device):
                outputs = model(batch_x)
                loss = criterion(outputs, batch_y)

            total_loss += loss.item() * batch_y.size(0)
            predictions.extend(outputs.argmax(1).cpu().numpy())
            targets.extend(batch_y.cpu().numpy())

    predictions = np.asarray(predictions)
    targets = np.asarray(targets)
    metrics = metrics_from_predictions(
        targets,
        predictions,
        num_classes,
    )
    metrics["loss"] = total_loss / max(1, len(targets))
    metrics["predictions"] = predictions
    metrics["targets"] = targets
    return metrics


# %% =============================================================================
# TRAINING
# =============================================================================


def create_curriculum_loader(
    dataset,
    model,
    device,
    trainer,
    subject_index,
    epoch,
    max_epochs,
    training_batch_size,
    confidence_batch_size,
    data_loader_options,
):
    difficulty = trainer.calculate_difficulty(
        subject_index,
        epoch,
        max_epochs,
    )
    number_of_samples = max(
        1,
        int(len(dataset) * difficulty),
    )
    subset_indices = np.random.choice(
        len(dataset),
        number_of_samples,
        replace=True,
    )
    subset = Subset(dataset, subset_indices.tolist())
    sample_weights = np.ones(len(subset), dtype=np.float64)

    if epoch > 10 and len(subset) > 0:
        model.eval()
        confidences = []
        confidence_loader = DataLoader(
            subset,
            batch_size=confidence_batch_size,
            shuffle=False,
            **data_loader_options,
        )

        # Kept in full precision because these confidences directly determine
        # the original curriculum's training weights.
        with torch.inference_mode():
            for batch_x, _ in confidence_loader:
                outputs = model(
                    batch_x.to(device, non_blocking=True)
                )
                confidences.extend(
                    F.softmax(outputs, dim=1)
                    .max(1)[0]
                    .cpu()
                    .numpy()
                )

        sample_weights = 1.0 - np.asarray(confidences)

        if sample_weights.sum() > 0:
            sample_weights = (
                sample_weights
                / sample_weights.sum()
                * len(sample_weights)
            )

    sampler = WeightedRandomSampler(
        torch.as_tensor(sample_weights, dtype=torch.double),
        len(subset),
        replacement=True,
    )
    loader = DataLoader(
        subset,
        batch_size=training_batch_size,
        sampler=sampler,
        **data_loader_options,
    )
    return loader, len(subset), difficulty


def train_one_run(
    variant,
    train_x,
    train_y,
    validation_x,
    validation_y,
    test_x,
    test_y,
    num_classes,
    subject_index,
    run_seed,
    device,
    settings,
    curriculum_trainer=None,
):
    start_time = time.perf_counter()

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    set_seed(run_seed, settings.fast_mode)

    model = OriginalFullArchitecture(
        train_x.shape[1],
        num_classes,
        use_se=variant.use_se,
        use_attention=variant.use_attention,
    )

    model = model.to(device)
    parameter_count = sum(
        parameter.numel()
        for parameter in model.parameters()
        if parameter.requires_grad
    )

    criterion = LabelSmoothingCrossEntropy(
        settings.label_smoothing
    )
    optimizer = AdamW(
        model.parameters(),
        lr=settings.learning_rate,
        weight_decay=settings.weight_decay,
    )
    one_cycle_scheduler = OneCycleLR(
        optimizer,
        max_lr=settings.maximum_learning_rate,
        total_steps=settings.max_epochs,
        pct_start=settings.one_cycle_pct_start,
    )
    plateau_scheduler = ReduceLROnPlateau(
        optimizer,
        mode="max",
        factor=settings.plateau_factor,
        patience=settings.plateau_patience,
    )
    gradient_scaler = GradScaler(
        device.type,
        enabled=device.type == "cuda",
    )

    options = loader_options(
        device,
        settings.num_workers,
        settings.pin_memory,
    )
    train_dataset = TensorDataset(
        torch.from_numpy(train_x),
        torch.from_numpy(train_y).long(),
    )
    validation_loader = DataLoader(
        TensorDataset(
            torch.from_numpy(validation_x),
            torch.from_numpy(validation_y).long(),
        ),
        batch_size=settings.validation_batch_size,
        shuffle=False,
        **options,
    )
    test_loader = DataLoader(
        TensorDataset(
            torch.from_numpy(test_x),
            torch.from_numpy(test_y).long(),
        ),
        batch_size=settings.validation_batch_size,
        shuffle=False,
        **options,
    )

    if curriculum_trainer is None:
        curriculum_trainer = DataDrivenCurriculumTrainer(
            settings.number_of_subjects,
            num_classes,
        )

    best_validation_accuracy = -np.inf
    best_validation_balanced_accuracy = np.nan
    best_validation_macro_f1 = np.nan
    best_epoch = -1
    best_model_state = None
    history = []

    for epoch in range(settings.max_epochs):
        train_loader, denominator, difficulty = (
            create_curriculum_loader(
                train_dataset,
                model,
                device,
                curriculum_trainer,
                subject_index,
                epoch,
                settings.max_epochs,
                settings.training_batch_size,
                settings.confidence_batch_size,
                options,
            )
        )

        model.train()
        epoch_loss = 0.0
        correct = 0

        for batch_x, batch_y in train_loader:
            if variant.use_augmentation:
                batch_x = apply_gaussian_noise(
                    batch_x,
                    settings.noise_std,
                    settings.noise_probability,
                )
                batch_x = apply_channel_dropout(
                    batch_x,
                    settings.channel_dropout_rate,
                    settings.channel_dropout_probability,
                )

            batch_x = batch_x.to(device, non_blocking=True)
            batch_y = batch_y.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)

            with amp_context(device):
                outputs = model(batch_x)
                loss = criterion(outputs, batch_y)

            gradient_scaler.scale(loss).backward()
            gradient_scaler.step(optimizer)
            gradient_scaler.update()

            epoch_loss += loss.item() * batch_y.size(0)
            correct += (
                outputs.argmax(1) == batch_y
            ).sum().item()

        one_cycle_scheduler.step()

        validation = evaluate_model(
            model,
            validation_loader,
            device,
            criterion,
            num_classes,
        )
        plateau_scheduler.step(validation["accuracy"])

        curriculum_trainer.update_subject_metrics(
            subject_index,
            validation["accuracy"],
            validation["loss"],
            validation["targets"],
        )

        history.append(
            {
                "epoch": epoch + 1,
                "train_loss": epoch_loss / denominator,
                "train_accuracy": correct / denominator,
                "validation_loss": validation["loss"],
                "validation_accuracy": validation["accuracy"],
                "validation_balanced_accuracy": validation[
                    "balanced_accuracy"
                ],
                "validation_macro_f1": validation["macro_f1"],
                "curriculum_fraction": difficulty,
                "learning_rate": optimizer.param_groups[0]["lr"],
            }
        )

        if validation["accuracy"] > best_validation_accuracy:
            best_validation_accuracy = validation["accuracy"]
            best_validation_balanced_accuracy = validation[
                "balanced_accuracy"
            ]
            best_validation_macro_f1 = validation["macro_f1"]
            best_epoch = epoch + 1
            best_model_state = copy.deepcopy(model.state_dict())

        if (
            epoch == 0
            or (epoch + 1) % settings.progress_every == 0
            or epoch + 1 == settings.max_epochs
        ):
            print(
                f"    Epoch {epoch + 1:>3}/{settings.max_epochs} | "
                f"train acc={correct / denominator:.3f} | "
                f"val acc={validation['accuracy']:.3f} | "
                f"val F1={validation['macro_f1']:.3f}"
            )

    if best_model_state is None:
        raise RuntimeError("Training did not produce a valid checkpoint")

    model.load_state_dict(best_model_state)
    test = evaluate_model(
        model,
        test_loader,
        device,
        criterion,
        num_classes,
    )

    training_info = {
        "best_epoch": best_epoch,
        "best_validation_accuracy": best_validation_accuracy,
        "best_validation_balanced_accuracy": (
            best_validation_balanced_accuracy
        ),
        "best_validation_macro_f1": best_validation_macro_f1,
        "epochs_trained": settings.max_epochs,
        "runtime_seconds": time.perf_counter() - start_time,
        "peak_gpu_memory_gb": (
            torch.cuda.max_memory_allocated(device) / 1024**3
            if device.type == "cuda"
            else np.nan
        ),
        "parameter_count": parameter_count,
    }

    state_to_save = (
        best_model_state
        if settings.save_models
        else None
    )
    return test, history, training_info, state_to_save


# %% =============================================================================
# STUDY ORCHESTRATION
# =============================================================================


def build_spyder_settings():
    if FULL_MODEL_RECIPE_CHECK:
        print("=" * 78)
        print(
            "FULL-MODEL RECIPE CHECK: full | Subject 1 | "
            "calibration 15 | seed 42 | 250 epochs"
        )
        print("Set FULL_MODEL_RECIPE_CHECK = False after reviewing it.")
        print("=" * 78)
        variants = ["full"]
        calibration_values = [15]
        seeds = [42]
        subjects = [0]
        output = OUTPUT_DIRECTORY / "full_model_recipe_check"
    else:
        variants = list(SELECTED_VARIANTS)
        calibration_values = list(CALIBRATION_TRIALS_PER_CLASS)
        seeds = list(RANDOM_SEEDS)
        subjects = (
            None
            if SUBJECT_INDICES is None
            else list(SUBJECT_INDICES)
        )
        output = OUTPUT_DIRECTORY

    unknown = sorted(set(variants) - set(VARIANTS))
    if unknown:
        raise ValueError(
            f"Unknown variants: {unknown}. Available: {sorted(VARIANTS)}"
        )
    if any(value < 0 for value in calibration_values):
        raise ValueError("Calibration trial counts must be nonnegative")
    if (
        CARRY_CURRICULUM_STATE_BETWEEN_RUNS
        and RESUME_COMPLETED_RUNS
    ):
        raise ValueError(
            "Curriculum-state carryover cannot be resumed safely. "
            "Set RESUME_COMPLETED_RUNS = False."
        )

    return SimpleNamespace(
        data=Path(DATA_FILE),
        output=Path(output),
        variants=variants,
        cal_trials=calibration_values,
        seeds=seeds,
        subjects=subjects,
        max_epochs=MAX_EPOCHS,
        training_batch_size=TRAINING_BATCH_SIZE,
        validation_batch_size=VALIDATION_BATCH_SIZE,
        confidence_batch_size=CONFIDENCE_BATCH_SIZE,
        learning_rate=LEARNING_RATE,
        maximum_learning_rate=MAXIMUM_LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
        label_smoothing=LABEL_SMOOTHING,
        one_cycle_pct_start=ONE_CYCLE_PCT_START,
        plateau_factor=PLATEAU_FACTOR,
        plateau_patience=PLATEAU_PATIENCE,
        noise_std=GAUSSIAN_NOISE_STD,
        noise_probability=GAUSSIAN_NOISE_PROBABILITY,
        channel_dropout_rate=CHANNEL_DROPOUT_RATE,
        channel_dropout_probability=CHANNEL_DROPOUT_PROBABILITY,
        downsample=TEMPORAL_DOWNSAMPLE_FACTOR,
        cpu=FORCE_CPU,
        fast_mode=FAST_MODE,
        pin_memory=PIN_MEMORY,
        num_workers=NUM_DATALOADER_WORKERS,
        progress_every=PROGRESS_EVERY_N_EPOCHS,
        save_models=SAVE_MODEL_WEIGHTS,
        resume=RESUME_COMPLETED_RUNS,
        validation_seed=VALIDATION_SPLIT_SEED,
        calibration_seed=CALIBRATION_SELECTION_SEED,
        data_splits_change_with_seed=DATA_SPLITS_CHANGE_WITH_RANDOM_SEED,
        nested_calibration=USE_NESTED_CALIBRATION_SETS,
        carry_curriculum_state=(
            CARRY_CURRICULUM_STATE_BETWEEN_RUNS
        ),
    )


def parse_arguments():
    parser = argparse.ArgumentParser(
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument("--data", type=Path, default=DATA_FILE)
    parser.add_argument("--output", type=Path, default=OUTPUT_DIRECTORY)
    parser.add_argument(
        "--variants",
        nargs="+",
        choices=sorted(VARIANTS),
        default=list(VARIANTS),
    )
    parser.add_argument("--cal-trials", nargs="+", type=int, default=[0, 15])
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 52, 62, 72, 82])
    parser.add_argument("--subjects", nargs="+", type=int)
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--deterministic", dest="fast_mode", action="store_false")
    parser.add_argument("--save-models", action="store_true")
    parser.add_argument("--no-resume", dest="resume", action="store_false")
    parser.set_defaults(fast_mode=True, resume=True)
    arguments = parser.parse_args()

    unknown = sorted(set(arguments.variants) - set(VARIANTS))
    if unknown:
        raise ValueError(
            f"Unknown variants: {unknown}. Available: {sorted(VARIANTS)}"
        )
    if any(value < 0 for value in arguments.cal_trials):
        raise ValueError("Calibration trial counts must be nonnegative")

    # Fixed original recipe and safe acceleration settings. The command line
    # controls only study selection, output, device, determinism, and resume.
    arguments.max_epochs = MAX_EPOCHS
    arguments.training_batch_size = TRAINING_BATCH_SIZE
    arguments.validation_batch_size = VALIDATION_BATCH_SIZE
    arguments.confidence_batch_size = CONFIDENCE_BATCH_SIZE
    arguments.learning_rate = LEARNING_RATE
    arguments.maximum_learning_rate = MAXIMUM_LEARNING_RATE
    arguments.weight_decay = WEIGHT_DECAY
    arguments.label_smoothing = LABEL_SMOOTHING
    arguments.one_cycle_pct_start = ONE_CYCLE_PCT_START
    arguments.plateau_factor = PLATEAU_FACTOR
    arguments.plateau_patience = PLATEAU_PATIENCE
    arguments.noise_std = GAUSSIAN_NOISE_STD
    arguments.noise_probability = GAUSSIAN_NOISE_PROBABILITY
    arguments.channel_dropout_rate = CHANNEL_DROPOUT_RATE
    arguments.channel_dropout_probability = (
        CHANNEL_DROPOUT_PROBABILITY
    )
    arguments.downsample = TEMPORAL_DOWNSAMPLE_FACTOR
    arguments.pin_memory = PIN_MEMORY
    arguments.num_workers = NUM_DATALOADER_WORKERS
    arguments.progress_every = PROGRESS_EVERY_N_EPOCHS
    arguments.validation_seed = VALIDATION_SPLIT_SEED
    arguments.calibration_seed = CALIBRATION_SELECTION_SEED
    arguments.data_splits_change_with_seed = (
        DATA_SPLITS_CHANGE_WITH_RANDOM_SEED
    )
    arguments.nested_calibration = USE_NESTED_CALIBRATION_SETS
    arguments.carry_curriculum_state = (
        CARRY_CURRICULUM_STATE_BETWEEN_RUNS
    )

    if arguments.carry_curriculum_state and arguments.resume:
        raise ValueError(
            "Curriculum-state carryover cannot be resumed safely. "
            "Use --no-resume."
        )

    return arguments


def main(settings):
    if not settings.data.is_file():
        raise FileNotFoundError(
            "Dataset not found. Update DATA_FILE in the configuration cell.\n"
            f"Current DATA_FILE:\n{settings.data.resolve()}"
        )

    device = torch.device(
        "cuda"
        if torch.cuda.is_available() and not settings.cpu
        else "cpu"
    )
    configure_acceleration(device, settings.fast_mode)

    print(f"Device: {device}")
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(
            f"AMP: enabled | TF32: {settings.fast_mode} | "
            f"training batch: {settings.training_batch_size} | "
            f"epochs: {settings.max_epochs}"
        )
    else:
        print("WARNING: CUDA unavailable; training will be slow.")

    trials_all, labels_all, class_names = load_dataset(
        settings.data,
        settings.downsample,
    )
    settings.number_of_subjects = len(trials_all)

    subjects = (
        list(range(len(trials_all)))
        if settings.subjects is None
        else list(settings.subjects)
    )
    invalid = [
        subject
        for subject in subjects
        if subject < 0 or subject >= len(trials_all)
    ]
    if invalid:
        raise ValueError(f"Invalid zero-based subject indices: {invalid}")

    settings.output.mkdir(parents=True, exist_ok=True)
    configuration = {
        **vars(settings),
        "data": str(settings.data),
        "output": str(settings.output),
        "device": str(device),
        "class_names": class_names,
        "recipe": "original_supplied_code",
        "attention_softmax_dimension": 1,
    }
    (settings.output / "run_config.json").write_text(
        json.dumps(configuration, indent=2),
        encoding="utf-8",
    )

    results_file = settings.output / "ablation_results_long.csv"
    if settings.resume and results_file.is_file():
        previous = pd.read_csv(results_file)
        # Ignore legacy rows from ablations that are no longer part of the
        # repository study design.
        previous = previous[previous["variant"].isin(VARIANTS)].copy()
        rows = previous.to_dict("records")
        completed = {
            (
                str(row.variant),
                int(row.seed),
                int(row.subject),
                int(row.calibration_trials_per_class),
            )
            for row in previous.itertuples(index=False)
        }
        print(f"Resume: {len(completed)} completed run(s) found.")
    else:
        rows = []
        completed = set()

    carried_trainers = {}

    for base_seed in settings.seeds:
        data_seed_offset = base_seed if settings.data_splits_change_with_seed else 0

        for subject in subjects:
            validation_seed = settings.validation_seed + data_seed_offset
            calibration_seed = (
                settings.calibration_seed
                + data_seed_offset
                + 10_003 * subject
            )
            manifest = make_split_manifest(
                labels_all,
                subject,
                settings.cal_trials,
                validation_seed,
                calibration_seed,
                settings.nested_calibration,
            )
            manifest_directory = settings.output / "splits"
            manifest_directory.mkdir(parents=True, exist_ok=True)
            manifest_file = manifest_directory / (
                f"data_seed_{data_seed_offset}_subject_{subject + 1}.json"
            )
            manifest_file.write_text(
                json.dumps(manifest, indent=2),
                encoding="utf-8",
            )

            other_x = np.concatenate(
                [
                    trials
                    for index, trials in enumerate(trials_all)
                    if index != subject
                ]
            )
            other_y = np.concatenate(
                [
                    labels
                    for index, labels in enumerate(labels_all)
                    if index != subject
                ]
            )
            train_indices = np.asarray(
                manifest["train_indices"],
                dtype=int,
            )
            validation_indices = np.asarray(
                manifest["validation_indices"],
                dtype=int,
            )

            for number_of_calibration_trials in settings.cal_trials:
                pending_variants = [
                    variant_name
                    for variant_name in settings.variants
                    if (
                        variant_name,
                        base_seed,
                        subject + 1,
                        number_of_calibration_trials,
                    )
                    not in completed
                ]
                if not pending_variants:
                    continue

                calibration_information = manifest["calibration"][
                    str(number_of_calibration_trials)
                ]
                calibration_indices = np.asarray(
                    calibration_information["calibration_indices"],
                    dtype=int,
                )
                test_indices = np.asarray(
                    calibration_information["test_indices"],
                    dtype=int,
                )

                if len(test_indices) == 0:
                    print(
                        f"Skipping Subject {subject + 1}, calibration "
                        f"{number_of_calibration_trials}: no test samples."
                    )
                    continue

                core_train_x = other_x[train_indices]
                core_train_y = other_y[train_indices]

                if len(calibration_indices):
                    train_x = np.concatenate(
                        [
                            core_train_x,
                            trials_all[subject][calibration_indices],
                        ]
                    )
                    train_y = np.concatenate(
                        [
                            core_train_y,
                            labels_all[subject][calibration_indices],
                        ]
                    )
                else:
                    train_x = core_train_x
                    train_y = core_train_y

                validation_x = other_x[validation_indices]
                validation_y = other_y[validation_indices]
                test_x = trials_all[subject][test_indices]
                test_y = labels_all[subject][test_indices]

                train_x, validation_x, test_x = scale_data(
                    train_x,
                    validation_x,
                    test_x,
                )

                for variant_name in pending_variants:
                    variant = VARIANTS[variant_name]
                    run_key = (
                        variant_name,
                        base_seed,
                        subject + 1,
                        number_of_calibration_trials,
                    )

                    if settings.carry_curriculum_state:
                        trainer_key = (
                            base_seed,
                            variant_name,
                        )
                        trainer = carried_trainers.setdefault(
                            trainer_key,
                            DataDrivenCurriculumTrainer(
                                len(trials_all),
                                len(class_names),
                            ),
                        )
                    else:
                        trainer = DataDrivenCurriculumTrainer(
                            len(trials_all),
                            len(class_names),
                        )

                    print(
                        f"seed={base_seed} | subject={subject + 1} | "
                        f"cal={number_of_calibration_trials} | "
                        f"variant={variant_name}"
                    )
                    test, history, information, state = train_one_run(
                        variant,
                        train_x,
                        train_y,
                        validation_x,
                        validation_y,
                        test_x,
                        test_y,
                        len(class_names),
                        subject,
                        base_seed,
                        device,
                        settings,
                        trainer,
                    )

                    run_directory = (
                        settings.output
                        / variant_name
                        / f"seed_{base_seed}"
                        / f"subject_{subject + 1}"
                        / f"cal_{number_of_calibration_trials}"
                    )
                    run_directory.mkdir(parents=True, exist_ok=True)
                    pd.DataFrame(history).to_csv(
                        run_directory / "history.csv",
                        index=False,
                    )
                    np.save(
                        run_directory / "confusion_matrix.npy",
                        test["confusion_matrix"],
                    )

                    if settings.save_models:
                        torch.save(
                            state,
                            run_directory / "best_model.pth",
                        )

                    row = {
                        "variant": variant_name,
                        "seed": base_seed,
                        "subject": subject + 1,
                        "calibration_trials_per_class": number_of_calibration_trials,
                        "n_test": len(test_y),
                        "best_epoch": information["best_epoch"],
                        "best_val_accuracy": information[
                            "best_validation_accuracy"
                        ],
                        "best_val_balanced_accuracy": information[
                            "best_validation_balanced_accuracy"
                        ],
                        "best_val_macro_f1": information[
                            "best_validation_macro_f1"
                        ],
                        "epochs_trained": information["epochs_trained"],
                        "stopped_early": False,
                        "runtime_seconds": information["runtime_seconds"],
                        "peak_gpu_memory_gb": information[
                            "peak_gpu_memory_gb"
                        ],
                        "parameter_count": information["parameter_count"],
                        "accuracy": test["accuracy"],
                        "balanced_accuracy": test["balanced_accuracy"],
                        "macro_f1": test["macro_f1"],
                        "training_batch_size": settings.training_batch_size,
                        "max_epochs": settings.max_epochs,
                        "recipe": "original_supplied_code",
                    }
                    rows.append(row)
                    pd.DataFrame(rows).to_csv(
                        results_file,
                        index=False,
                    )
                    completed.add(run_key)

    results = pd.DataFrame(rows)
    if results.empty:
        raise RuntimeError("No experiments completed")

    summary = (
        results.groupby(
            ["variant", "calibration_trials_per_class"],
            as_index=False,
        )
        .agg(
            n_runs=("accuracy", "size"),
            accuracy_mean=("accuracy", "mean"),
            accuracy_sd=("accuracy", "std"),
            balanced_accuracy_mean=("balanced_accuracy", "mean"),
            balanced_accuracy_sd=("balanced_accuracy", "std"),
            macro_f1_mean=("macro_f1", "mean"),
            macro_f1_sd=("macro_f1", "std"),
            parameter_count=("parameter_count", "first"),
            mean_runtime_seconds=("runtime_seconds", "mean"),
            peak_gpu_memory_gb=("peak_gpu_memory_gb", "max"),
        )
    )
    summary.to_csv(
        settings.output / "ablation_summary.csv",
        index=False,
    )
    print(f"\nStudy complete. Results saved to:\n{settings.output.resolve()}")


if __name__ == "__main__":
    study_settings = (
        parse_arguments()
        if USE_COMMAND_LINE_ARGUMENTS
        else build_spyder_settings()
    )
    main(study_settings)
