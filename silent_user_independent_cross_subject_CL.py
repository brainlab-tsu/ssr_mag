# -*- coding: utf-8 -*-
"""
Complete User Independent Classification for MxG-Silent Speech.

This script implements a deep learning pipeline for silent speech classification
using MxG data. It features:
1.  **A custom 1D CNN architecture** with Depthwise Separable Convolutions,
    Squeeze-and-Excitation blocks, and Multi-Scale Attention.
2.  **Label Smoothing Cross-Entropy** for robust classification.
3.  **Data-Driven Curriculum Learning **: Samples are dynamically
    weighted based on their difficulty (model's confidence/loss), allowing
    the model to focus more on harder examples as training progresses.
4.  **Cross-subject evaluation** with varying numbers of calibration trials
    to simulate personalized model adaptation.
5.  **Data Augmentation**: Gaussian Noise Injection and Channel Dropout are
    applied during training to improve model robustness.
6.  **results saved**: learning curves, confusion matrices (
    reflecting test set performance of the best model), detailed history,
    and best model weights are saved for each experiment run.
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset, Subset, WeightedRandomSampler
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix
import pickle
from collections import defaultdict
import random
import os
from torch.optim.lr_scheduler import OneCycleLR, ReduceLROnPlateau
from torch.amp import autocast, GradScaler
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
from tqdm import tqdm
from scipy.stats import linregress


# --- Global Utility Functions ---
def set_seed(seed=42):
    """
    Sets random seeds for reproducibility across numpy, torch, and random module.

    Args:
        seed (int): The seed value to use for all random number generators.
    """
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

def apply_gaussian_noise(x: torch.Tensor, std: float, prob: float) -> torch.Tensor:
    """
    Applies Gaussian noise to the input tensor with a given probability.

    Args:
        x (torch.Tensor): Input tensor (e.g., a batch of MxG trials).
                          Expected shape: (batch_size, channels, timesteps).
        std (float): Standard deviation of the Gaussian noise.
        prob (float): Probability of applying noise to a given batch.

    Returns:
        torch.Tensor: Tensor with Gaussian noise applied, or original tensor if not applied.
    """
    if random.random() < prob:
        noise = torch.randn_like(x) * std
        return x + noise
    return x

def apply_channel_dropout(x: torch.Tensor, dropout_rate: float, prob: float) -> torch.Tensor:
    """
    Randomly drops out a percentage of channels in the input tensor
    with a given probability.

    Args:
        x (torch.Tensor): Input tensor (e.g., a batch of MxG trials).
                          Expected shape: (batch_size, channels, timesteps).
        dropout_rate (float): Proportion of channels to drop (e.g., 0.1 for 10%).
        prob (float): Probability of applying channel dropout to a given batch.

    Returns:
        torch.Tensor: Tensor with channels dropped out, or original tensor if not applied.
    """
    if random.random() < prob:
        num_channels = x.shape[1]
        num_channels_to_drop = int(num_channels * dropout_rate)
        if num_channels_to_drop > 0:
            # Create a mask to zero out channels
            mask = torch.ones(num_channels, device=x.device, dtype=x.dtype)
            dropout_indices = torch.randperm(num_channels)[:num_channels_to_drop]
            mask[dropout_indices] = 0
            # Apply mask across the channel dimension
            return x * mask.view(1, num_channels, 1)
    return x


def evaluate_model(model, dataloader, device, criterion=None, num_classes=None):
    """
    Evaluates the model's performance on a given dataset and returns predictions,
    true labels, and a confusion matrix.

    Args:
        model (nn.Module): The neural network model to evaluate.
        dataloader (DataLoader): DataLoader for the dataset to evaluate.
        device (torch.device): The device (CPU or GPU) to run the evaluation on.
        criterion (nn.Module, optional): The loss function to calculate average loss.
                                         Defaults to None.
        num_classes (int): Total number of classes. Required for confusion_matrix labels.

    Returns:
        tuple: (accuracy, average_loss, all_predictions, all_true_labels, confusion_matrix)
    """
    model.eval() # Set model to evaluation mode
    all_preds = []
    all_targets = []
    total_loss = 0
    
    with torch.no_grad(): # Disable gradient calculations for evaluation
        for x, y in dataloader:
            x, y = x.to(device), y.to(device)
            
            with autocast(device_type='cuda', dtype=torch.float16):
                outputs = model(x)
                
                if criterion:
                    loss = criterion(outputs, y)
                    total_loss += loss.item() * x.size(0)
                    
            _, preds = torch.max(outputs, 1)
            all_preds.extend(preds.cpu().numpy())
            all_targets.extend(y.cpu().numpy())
    
    accuracy = (np.array(all_preds) == np.array(all_targets)).mean()
    avg_loss = total_loss / len(dataloader.dataset) if criterion and len(dataloader.dataset) > 0 else 0.0
    
    # Calculate confusion matrix for this evaluation run
    cm_local = confusion_matrix(all_targets, all_preds, labels=range(num_classes)) if num_classes is not None else None
    
    return accuracy, avg_loss, all_preds, all_targets, cm_local

def plot_learning_curves(history, subject_idx, cal_trials, save_dir="results"):
    """
    Plots and saves the training, validation, and test accuracy and loss curves
    over epochs.

    Args:
        history (dict): A dictionary containing lists of metrics per epoch.
                        Expected keys: 'epoch', 'train_acc', 'val_acc', 'test_acc',
                                       'loss', 'val_loss', 'test_loss', 'lr'.
        subject_idx (int): The 1-based index of the current subject.
        cal_trials (int): The number of calibration trials used for this run.
        save_dir (str): Directory where the plot will be saved.
    """
    os.makedirs(save_dir, exist_ok=True)
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6)) 

    # Plot Accuracy
    ax1.plot(history['epoch'], history['train_acc'], label='Train Accuracy')
    ax1.plot(history['epoch'], history['val_acc'], label='Validation Accuracy')
    ax1.plot(history['epoch'], history['test_acc'], label='Test Accuracy')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Accuracy')
    ax1.set_title(f'Subject {subject_idx} - Cal {cal_trials} - Accuracy')
    ax1.legend()
    ax1.grid(True)
    
    # Plot Loss
    ax2.plot(history['epoch'], history['loss'], label='Train Loss')
    ax2.plot(history['epoch'], history['val_loss'], label='Validation Loss')
    ax2.plot(history['epoch'], history['test_loss'], label='Test Loss')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Loss')
    ax2.set_title(f'Subject {subject_idx} - Cal {cal_trials} - Loss')
    ax2.legend()
    ax2.grid(True)
    
    plt.tight_layout() 
    plt.savefig(f"{save_dir}/subject_{subject_idx}_cal_{cal_trials}_learning_curves.png")
    plt.close() 

def plot_confusion_matrix(cm, class_names, subject_idx, cal_trials, normalize=True, save_dir="results"):
    """
    Plots and saves a confusion matrix.

    Args:
        cm (np.ndarray): The confusion matrix to plot.
        class_names (list): List of class names for labels.
        subject_idx (int): The 1-based index of the current subject.
        cal_trials (int): The number of calibration trials used for this run.
        normalize (bool): If True, normalize the confusion matrix to show percentages.
                          Defaults to True.
        save_dir (str): Directory where the plot will be saved.
    """
    os.makedirs(save_dir, exist_ok=True)
    
    if normalize:
        # Normalize by sum of each row (true label) to show recall
        cm = cm.astype('float') / (cm.sum(axis=1)[:, np.newaxis] + 1e-9)
        fmt = '.2f' 
    else:
        fmt = 'd'
    
    plt.figure(figsize=(10, 8)) 
    sns.heatmap(cm, annot=True, fmt=fmt, cmap='Blues', 
                xticklabels=class_names, yticklabels=class_names,
                cbar=False) 
    plt.title(f'Subject {subject_idx} - Cal {cal_trials} - Confusion Matrix')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.tight_layout()
    plt.savefig(f"{save_dir}/subject_{subject_idx}_cal_{cal_trials}_confusion_matrix.png")
    plt.close()

# --- Model Components ---
class DepthwiseSeparableConv(nn.Module):
    """
    Implements a Depthwise Separable Convolution block.
    This factorizes a standard convolution into a depthwise convolution
    (filters applied independently to each input channel) and a pointwise
    convolution (1x1 convolution across channels). This reduces parameters
    and computation.
    """
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int):
        """
        Initializes the DepthwiseSeparableConv block.

        Args:
            in_channels (int): Number of input channels.
            out_channels (int): Number of output channels.
            kernel_size (int): Size of the convolutional kernel.
        """
        super().__init__()
        # Depthwise convolution: groups=in_channels means 1 filter per input channel
        self.depthwise = nn.Conv1d(
            in_channels, in_channels, kernel_size,
            padding=kernel_size//2, groups=in_channels, bias=False
        )
        # Pointwise convolution: 1x1 convolution to combine channels
        self.pointwise = nn.Conv1d(in_channels, out_channels, 1, bias=False)
        self.bn = nn.BatchNorm1d(out_channels) # Batch normalization
        self.act = nn.GELU() # GELU activation function

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass for the DepthwiseSeparableConv block.

        Args:
            x (torch.Tensor): Input tensor. Expected shape: (batch_size, in_channels, timesteps).

        Returns:
            torch.Tensor: Output tensor. Shape: (batch_size, out_channels, timesteps).
        """
        x = self.depthwise(x)
        x = self.pointwise(x)
        x = self.bn(x)
        return self.act(x)

class SqueezeExcitation(nn.Module):
    """
    Implements a Squeeze-and-Excitation (SE) block.
    This module adaptively recalibrates channel-wise feature responses
    by explicitly modeling interdependencies between channels.
    """
    def __init__(self, channels: int, reduction: int = 8):
        """
        Initializes the SqueezeExcitation block.

        Args:
            channels (int): Number of input channels.
            reduction (int): Reduction ratio for the hidden dimension in the FC layers.
        """
        super().__init__()
        # Squeeze operation: Global Average Pooling (across time dimension)
        # Excitation operation: Two fully connected layers
        self.fc = nn.Sequential(
            nn.Linear(channels, channels // reduction), # First FC layer (reduces channels)
            nn.GELU(), # GELU activation
            nn.Linear(channels // reduction, channels), # Second FC layer (expands channels back)
            nn.Sigmoid() # Sigmoid to output attention weights between 0 and 1
        )
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass for the SqueezeExcitation block.

        Args:
            x (torch.Tensor): Input tensor. Expected shape: (batch_size, channels, timesteps).

        Returns:
            torch.Tensor: Output tensor with channel-wise attention applied.
                          Shape: (batch_size, channels, timesteps).
        """
        b, c, _ = x.size() # Get batch size and channels
        # Squeeze: Average pool across the time dimension and reshape
        y = F.adaptive_avg_pool1d(x, 1).view(b, c)
        # Excitation: Pass through FC layers and reshape for broadcasting
        y = self.fc(y).view(b, c, 1)
        # Scale the original input features by the attention weights
        return x * y

class MultiScaleAttention(nn.Module):
    """
    Implements a simplified Multi-Scale Attention mechanism.
    This block allows the model to selectively focus on different parts
    of the input features across different scales, potentially by looking
    at global representations (mean features).
    """
    def __init__(self, channels: int):
        """
        Initializes the MultiScaleAttention block.

        Args:
            channels (int): Number of input feature channels.
        """
        super().__init__()
        # Linear layers to transform input into Query, Key, and Value components
        self.query = nn.Linear(channels, channels)
        self.key = nn.Linear(channels, channels)
        self.value = nn.Linear(channels, channels)
        self.softmax = nn.Softmax(dim=1) # Softmax applied over the sequence length dimension

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass for the MultiScaleAttention block.

        Args:
            x (torch.Tensor): Input tensor. Expected shape: (batch_size, sequence_length, channels).
                              (Note: Input from previous layer needs permuting to this shape).

        Returns:
            torch.Tensor: Output tensor after applying attention.
                          Shape: (batch_size, sequence_length, channels).
        """
        # Linear transformations for Q, K, V
        q = self.query(x)
        k = self.key(x)
        v = self.value(x)
        
        # Calculate attention scores: Query * Key^T / sqrt(dimension)
        # torch.bmm performs batch matrix-matrix product
        attn = torch.bmm(q, k.transpose(1, 2)) / (x.size(-1) ** 0.5)
        attn = self.softmax(attn) # Apply softmax to get attention weights
        
        # Apply attention weights to Value
        return torch.bmm(attn, v)

class MxG2SilentSpeech(nn.Module):
    """
    The main neural network architecture for MxG-Silent Speech classification.
    This model combines convolutional layers for feature extraction,
    Squeeze-and-Excitation for channel recalibration, and Multi-Scale Attention
    for temporal dependencies, followed by a classifier head.
    """
    def __init__(self, input_channels: int = 40, num_classes: int = 4):
        """
        Initializes the MxG2SilentSpeech model.

        Args:
            input_channels (int): Number of input channels (e.g., EEG/MEG sensors).
            num_classes (int): Number of output classes (e.g., distinct silent speech commands).
        """
        super().__init__()
        # Initial convolutional block for feature extraction
        self.input_conv = nn.Sequential(
            nn.Conv1d(input_channels, 64, 15, padding=7, bias=False), # Large kernel to capture initial context
            nn.BatchNorm1d(64),
            nn.GELU()
        )
        self.input_pool = nn.AvgPool1d(4) # Downsample temporal dimension
        self.input_proj = nn.Sequential( # 1x1 conv for projection (used in residual connection)
            nn.Conv1d(64, 64, 1),
            nn.BatchNorm1d(64)
        )
        
        # First Depthwise Separable Block with Squeeze-Excitation and Max Pooling
        self.dw_block1 = nn.Sequential(
            DepthwiseSeparableConv(64, 128, 15), # Increase channels, capture temporal patterns
            SqueezeExcitation(128), # Channel-wise attention
            nn.MaxPool1d(2) # Further temporal downsampling
        )
        
        # Second Depthwise Separable Block with Squeeze-Excitation and Adaptive Pooling
        self.dw_block2 = nn.Sequential(
            DepthwiseSeparableConv(128, 256, 9), # Further increase channels
            SqueezeExcitation(256), # Channel-wise attention
            nn.AdaptiveAvgPool1d(25) # Adaptively pool to a fixed sequence length for attention
        )
        
        self.attention = MultiScaleAttention(256) # Multi-scale attention layer
        
        # Classifier head
        self.classifier = nn.Sequential(
            nn.utils.spectral_norm(nn.Linear(256, 512)), # Spectral Normalization for stability
            nn.LayerNorm(512), # Layer normalization
            nn.GELU(), # GELU activation
            nn.Dropout(0.5), # Dropout for regularization
            nn.Linear(512, num_classes) # Final classification layer
        )
        self._init_weights() # Initialize model weights

    def _init_weights(self):
        """Initializes weights of convolutional, linear, and normalization layers."""
        for m in self.modules():
            if isinstance(m, nn.Conv1d):
                # Kaiming normal initialization for convolutional layers
                mode = 'fan_out' if m.groups == 1 else 'fan_in'
                nn.init.kaiming_normal_(m.weight, mode=mode, nonlinearity='relu')
            elif isinstance(m, nn.Linear):
                # Xavier normal initialization for linear layers
                nn.init.xavier_normal_(m.weight)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0) # Initialize biases to zero
            elif isinstance(m, (nn.BatchNorm1d, nn.LayerNorm)):
                # Initialize BN/LN weights to 1 and biases to 0
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass for the MxG2SilentSpeech model.

        Args:
            x (torch.Tensor): Input tensor representing a batch of trials.
                              Expected shape: (batch_size, input_channels, timesteps).

        Returns:
            torch.Tensor: Logits for each class. Shape: (batch_size, num_classes).
        """
        # Initial convolution and pooling with a residual connection
        identity = self.input_pool(self.input_conv(x))
        x = self.input_proj(identity) + identity
        
        # Pass through depthwise separable blocks
        x = self.dw_block1(x)
        x = self.dw_block2(x)
        
        # Permute for attention mechanism (from B, C, L to B, L, C)
        x = x.permute(0, 2, 1)
        x = self.attention(x)
        
        # Global average pooling over the sequence length after attention
        x = x.mean(dim=1)
        
        # Pass through the classifier head
        return self.classifier(x)

# --- Loss Function ---
class LabelSmoothingCrossEntropy(nn.Module):
    """
    Implements Cross-Entropy loss with label smoothing.
    Label smoothing regularizes the model by preventing it from becoming
    overconfident in its predictions, making it more robust.
    """
    def __init__(self, smoothing: float = 0.1):
        """
        Initializes the LabelSmoothingCrossEntropy loss.

        Args:
            smoothing (float): The smoothing factor (epsilon).
                               A value between 0 and 1.
                               0 means no smoothing (standard one-hot).
        """
        super().__init__()
        self.smoothing = smoothing
        
    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """
        Calculates the label-smoothed cross-entropy loss.

        Args:
            logits (torch.Tensor): Raw model outputs (before softmax).
                                   Shape: (batch_size, num_classes).
            targets (torch.Tensor): True class labels (integer indices).
                                    Shape: (batch_size).

        Returns:
            torch.Tensor: The scalar mean loss over the batch.
        """
        confidence = 1.0 - self.smoothing
        log_probs = F.log_softmax(logits, dim=-1) # Compute log probabilities

        # Negative log-likelihood (NLL) loss for the true classes
        # .gather() selects elements at the target indices
        nll_loss = -log_probs.gather(dim=-1, index=targets.unsqueeze(1))
        nll_loss = nll_loss.squeeze(1) # Remove the extra dimension

        # Loss term for the uniform distribution (smooth part)
        smooth_loss = -log_probs.mean(dim=-1) # Average log-probs across class dimension

        # Combine NLL loss and smooth loss with the smoothing factor
        loss = confidence * nll_loss + self.smoothing * smooth_loss
        return loss.mean() # Return the mean loss over the batch

# --- Data-Driven Curriculum Trainer ---
class DataDrivenCurriculumTrainer:
    """
    Handles curriculum learning based on data-driven adaptations.
    It dynamically adjusts training sample selection based on subject performance
    and class balance, making harder samples more likely to be selected.
    """
    def __init__(self, num_subjects: int, num_classes: int):
        """
        Initializes the DataDrivenCurriculumTrainer.

        Args:
            num_subjects (int): Total number of subjects in the dataset.
            num_classes (int): Total number of classification classes.
        """
        self.num_subjects = num_subjects
        self.num_classes = num_classes
        self.subject_metrics = {
            i: {
                'val_acc_history': [], # Validation accuracy history
                'loss_history': [],    # Validation loss history
                'class_balance': 1.0,  # Class balance in the validation set
                'difficulty_factor': 1.0, # Multiplier for base difficulty (adapts curriculum)
                'performance_trend': 0.0 # Trend of recent validation accuracy
            }  
            for i in range(num_subjects)
        }
        # CMs are returned directly from evaluate_model.
        # self.confusion_matrices = {i: np.zeros((num_classes, num_classes)) for i in range(num_subjects)}
        
    def update_subject_metrics(self, subject_idx: int, val_acc: float, val_loss: float, y_true: np.ndarray = None):
        """
        Updates performance metrics for a specific subject after an evaluation epoch.

        Args:
            subject_idx (int): The index of the subject.
            val_acc (float): Validation accuracy for the current epoch.
            val_loss (float): Validation loss for the current epoch.
            y_true (np.ndarray, optional): True labels from the validation set, used for class balance.
                                           Defaults to None.
        """
        metrics = self.subject_metrics[subject_idx]
        metrics['val_acc_history'].append(val_acc)
        metrics['loss_history'].append(val_loss)
        
        if y_true is not None:
            unique, counts = np.unique(y_true, return_counts=True)
            metrics['class_balance'] = min(counts) / max(counts) if len(counts) > 0 else 1.0
            
        # Calculate performance trend based on recent validation accuracies
        if len(metrics['val_acc_history']) >= 5: # Needs at least 5 data points
            x = np.arange(5)
            y = metrics['val_acc_history'][-5:]
            # Linear regression to find the slope of accuracy trend
            metrics['performance_trend'] = linregress(x, y).slope
            
    def calculate_difficulty(self, subject_idx: int, epoch: int, max_epochs: int) -> float:
        """
        Calculates a dynamic difficulty factor for sampling training data,
        combining a base curriculum schedule with performance-based adjustments.

        Args:
            subject_idx (int): The index of the subject.
            epoch (int): The current training epoch (0-indexed).
            max_epochs (int): Total number of training epochs.

        Returns:
            float: A scalar value between 0.2 and 0.9, representing the proportion
                   of training samples (or "difficulty") to include in the current epoch.
        """
        metrics = self.subject_metrics[subject_idx]
        
        # Base curriculum schedule (fixed progression over epochs)
        progress = epoch / max_epochs
        if progress < 0.3:
            base_diff = 0.2 + 0.5 * (progress / 0.3) # Linear ramp up
        elif progress < 0.7:
            base_diff = 0.7 # Plateau
        else:
            base_diff = 0.9 - 0.2 * ((progress - 0.7) / 0.3) # Linear ramp down (to include all easier samples)
            
        # Performance-based adjustments to the difficulty factor
        if len(metrics['val_acc_history']) >= 5:
            recent_acc = np.mean(metrics['val_acc_history'][-5:])
            
            # Adjust difficulty factor based on recent performance trend
            if recent_acc < 0.4 and metrics['performance_trend'] < 0:
                metrics['difficulty_factor'] *= 0.9 # Model is struggling, make curriculum easier
            elif recent_acc > 0.7 and metrics['performance_trend'] > 0:
                metrics['difficulty_factor'] *= 1.1 # Model is performing well, make curriculum harder
                
            # Class balance adjustment: penalize imbalance, make curriculum harder if balanced
            metrics['difficulty_factor'] *= min(1.5, 1/(metrics['class_balance'] + 1e-9))
            
            # Clamp the difficulty factor to reasonable bounds
            metrics['difficulty_factor'] = max(0.7, min(1.3, metrics['difficulty_factor']))
            
        # Combine base difficulty with adaptive difficulty factor, and clamp final result
        return min(max(base_diff * metrics['difficulty_factor'], 0.2), 0.9)


# --- Main Execution Function ---
def main():
    """
    Executes the complete curriculum learning pipeline for silent speech classification.
    Performs leave-one-subject-out cross-validation, with varying calibration
    trials for each test subject.
    """
    set_seed(42) # reproducibility
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # --- 1. Load Dataset ---
    # Expects 'cross_subject_data50.pkl' to be in the same directory.
    # Change to 'cross_subject_data300.pkl' to test for higher freq. range
    # Data structure: 'trials_all' (list of numpy arrays, each for a subject)
    #                 'labels_all' (list of numpy arrays, each for a subject)
    try:
        with open("data_details/cross_subject_data50.pkl", "rb") as f:
            data = pickle.load(f)
            # Downsample time dimension by 10 for faster processing
            trials_all = [np.array(x[:, :, ::10], dtype=np.float32) for x in data["trials_all"]]
            labels_all = [LabelEncoder().fit_transform(x) for x in data["labels_all"]]
    except FileNotFoundError:
        print("Error: 'cross_subject_data50.pkl' not found. Please ensure the data file is in the same directory.")
        return # Exit if data file is missing

    # Determine number of classes from the labels
    num_classes = len(np.unique(np.concatenate(labels_all)))
    class_names = [str(i) for i in range(num_classes)] 

    # Experiment parameters
    num_cal_trials_list = list(range(0, 21)) # Range of calibration trials to test (0 to 20)
    all_results = [] # List to store results for all subject x calibration trial combinations

    # Define the base directory for all results 
    base_results_dir = "results/calibration_study/data_driven_cl_results"
    os.makedirs(base_results_dir, exist_ok=True) # Create the base directory 

    # Data Augmentation Parameters
    GAUSSIAN_NOISE_STD = 0.01
    GAUSSIAN_NOISE_PROB = 0.2
    CHANNEL_DROPOUT_RATE = 0.1
    CHANNEL_DROPOUT_PROB = 0

    # Initialize the curriculum trainer once. It will manage curriculum progression
    # and metrics across all subjects.
    trainer = DataDrivenCurriculumTrainer(len(trials_all), num_classes)

    # --- 2. Leave-One-Subject-Out Cross-Validation Loop ---
    for test_subject_idx in range(len(trials_all)):
        print(f"\n--- Processing Test Subject: {test_subject_idx + 1} ---")
        # Dictionary to store all results for the current test subject across different calibration trials
        subject_results = {'subject': test_subject_idx + 1}

        # Separate data for the current test subject (will be split into cal and remaining test)
        X_test_full = trials_all[test_subject_idx]
        y_test_full = labels_all[test_subject_idx]

        # Combine data from all other subjects for general training and validation
        other_subjects_X = [trials_all[j] for j in range(len(trials_all)) if j != test_subject_idx]
        other_subjects_y = [labels_all[j] for j in range(len(trials_all)) if j != test_subject_idx]
        X_train_val = np.concatenate(other_subjects_X)
        y_train_val = np.concatenate(other_subjects_y)

        # Split the combined 'other subjects' data into core training and validation sets.
        # This `X_core_train` will be the base for our dynamic curriculum sampling.
        X_core_train, X_val, y_core_train, y_val = train_test_split(
            X_train_val, y_train_val, test_size=0.2, stratify=y_train_val, random_state=42)

        # --- 3. Iterate Through Varying Numbers of Calibration Trials ---
        for num_cal_trials in num_cal_trials_list:
            print(f"  --- Calibration Trials: {num_cal_trials} ---")

            # --- Re-initialize Model and Training Components for each Calibration Trial setting ---
            # Each `num_cal_trials` scenario represents an independent training run,
            # requiring a fresh model, optimizer, and correctly reset learning rate schedulers.
            model = MxG2SilentSpeech(input_channels=X_core_train.shape[1], num_classes=num_classes).to(device) # input_channels based on X_core_train
            criterion = LabelSmoothingCrossEntropy(smoothing=0.1) # The loss function
            optimizer = optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4) # AdamW optimizer
            max_epochs = 250 # Total epochs for this specific calibration trial run
            
            # OneCycleLR scheduler (steps per epoch here)
            scheduler1 = OneCycleLR(optimizer, max_lr=3e-3, total_steps=max_epochs, pct_start=0.3)
            # ReduceLROnPlateau scheduler (monitors validation accuracy for LR reduction)
            scheduler2 = ReduceLROnPlateau(optimizer, mode='max', factor=0.5, patience=10)
            grad_scaler = GradScaler() # For automatic mixed precision training (AMP)

            # --- Calibration Data Preparation for this specific `num_cal_trials` setting ---
            # X_train_current and y_train_current will now include calibration samples for scaling and training
            X_train_current = X_core_train.copy() # Start with core training data
            y_train_current = y_core_train.copy()
            X_test_remaining = X_test_full.copy()
            y_test_remaining = y_test_full.copy()

            if num_cal_trials > 0:
                cal_indices = []
                for cls in range(num_classes):
                    cls_indices = np.where(y_test_full == cls)[0]
                    # Select `num_cal_trials` samples per class, or fewer if not enough available
                    if len(cls_indices) > 0:
                        selected = np.random.choice(cls_indices, min(num_cal_trials, len(cls_indices)), replace=False)
                        cal_indices.extend(selected)

                if cal_indices: # Only proceed if calibration samples were actually selected
                    cal_indices = np.array(cal_indices)
                    cal_samples_X = X_test_full[cal_indices]
                    cal_samples_y = y_test_full[cal_indices]

                    # Add calibration data to the training set
                    X_train_current = np.concatenate([X_core_train, cal_samples_X])
                    y_train_current = np.concatenate([y_core_train, cal_samples_y])
                    
                    # Update remaining test indices by removing calibration samples
                    remaining_indices = np.setdiff1d(np.arange(len(y_test_full)), cal_indices)
                    X_test_remaining = X_test_full[remaining_indices]
                    y_test_remaining = y_test_full[remaining_indices]

            # --- Normalization 
            # Scaler is fitted on the training data 
            scaler = StandardScaler()
            
            original_shape_train = X_train_current.shape
            X_train_reshaped = X_train_current.transpose(0, 2, 1).reshape(-1, original_shape_train[1])
            X_train_scaled = scaler.fit_transform(X_train_reshaped).reshape(original_shape_train[0], original_shape_train[2], original_shape_train[1]).transpose(0, 2, 1)

            original_shape_val = X_val.shape 
            X_val_reshaped = X_val.transpose(0, 2, 1).reshape(-1, original_shape_val[1])
            X_val_scaled = scaler.transform(X_val_reshaped).reshape(original_shape_val[0], original_shape_val[2], original_shape_val[1]).transpose(0, 2, 1)
            
            original_shape_test = X_test_remaining.shape
            X_test_reshaped = X_test_remaining.transpose(0, 2, 1).reshape(-1, original_shape_test[1])
            X_test_scaled = scaler.transform(X_test_reshaped).reshape(original_shape_test[0], original_shape_test[2], original_shape_test[1]).transpose(0, 2, 1)
            
            # Create datasets
            full_train_set_for_curriculum = TensorDataset(torch.FloatTensor(X_train_scaled), torch.LongTensor(y_train_current)) # main training set for CL
            val_set = TensorDataset(torch.FloatTensor(X_val_scaled), torch.LongTensor(y_val))
            test_set = TensorDataset(torch.FloatTensor(X_test_scaled), torch.LongTensor(y_test_remaining))
            
            val_loader = DataLoader(val_set, batch_size=256)
            test_loader = DataLoader(test_set, batch_size=256) 

            # Edge case where all test samples are used for calibration 
            if len(X_test_remaining) == 0:
                print(f"    Skipping {num_cal_trials} calibration trials as no test samples remain for evaluation.")
                # Placeholder results for this skipped configuration to maintain structure
                subject_results[f'{num_cal_trials}_cal'] = {
                    'best_val_acc': 0.0,
                    'best_test_acc': 0.0,
                    'best_epoch': 0,
                    'history': defaultdict(list), # Empty history for skipped runs
                    'confusion_matrix': np.zeros((num_classes, num_classes))
                }
                continue # Skip to the next num_cal_trials setting

            # --- 4. Training Loop for Current Calibration Setting ---
            best_val_acc = 0 # Tracks the highest validation accuracy achieved
            best_model_state = None # Stores the model weights at `best_val_acc`
            best_epoch = 0 # Records the epoch where `best_val_acc` was achieved
            history = defaultdict(list) # Dictionary to record epoch-wise metrics
            
            for epoch in tqdm(range(max_epochs), desc=f"Subj {test_subject_idx+1}, Cal {num_cal_trials} trials"):
                # --- Curriculum Learning: Dynamic difficulty sampling ---
                current_diff_factor = trainer.calculate_difficulty(test_subject_idx, epoch, max_epochs)
                n_samples_for_epoch = max(1, int(len(full_train_set_for_curriculum) * current_diff_factor))
                
                subset_indices = np.random.choice(len(full_train_set_for_curriculum), n_samples_for_epoch, replace=True)
                current_epoch_subset = Subset(full_train_set_for_curriculum, subset_indices)
                
                sample_weights = np.ones(len(current_epoch_subset))
                if epoch > 10 and len(current_epoch_subset) > 0: # Only after initial warming up
                    model.eval() # Set model to eval mode to get stable confidences
                    with torch.no_grad():
                        confidences = []
                        temp_loader = DataLoader(current_epoch_subset, batch_size=256, shuffle=False)
                        for x_batch, _ in temp_loader:
                            outputs = model(x_batch.to(device))
                            confidences.extend(F.softmax(outputs, dim=1).max(1)[0].cpu().numpy())
                            
                    sample_weights = 1 - np.array(confidences) # Harder samples (lower confidence) get higher weights
                    if sample_weights.sum() > 0:
                        sample_weights = sample_weights / sample_weights.sum() * len(sample_weights)
                    model.train() # Switch model back to train mode

                train_loader = DataLoader(
                    current_epoch_subset, batch_size=128,
                    sampler=WeightedRandomSampler(torch.DoubleTensor(sample_weights), len(current_epoch_subset), replacement=True)
                )

                # --- Training Step ---
                model.train() # Set model to training mode
                epoch_loss, correct = 0, 0

                for batch_x, batch_y in train_loader:
                    # Apply data augmentation ONLY during training
                    if model.training:
                        batch_x = apply_gaussian_noise(batch_x, GAUSSIAN_NOISE_STD, GAUSSIAN_NOISE_PROB)
                        batch_x = apply_channel_dropout(batch_x, CHANNEL_DROPOUT_RATE, CHANNEL_DROPOUT_PROB)

                    x, y = batch_x.to(device), batch_y.to(device)
                    optimizer.zero_grad() # Zero gradients before backward pass

                    with autocast(device_type='cuda', dtype=torch.float16): # Enable mixed precision
                        outputs = model(x)
                        loss = criterion(outputs, y) # Calculate loss

                    grad_scaler.scale(loss).backward() # Scale loss and perform backpropagation
                    grad_scaler.step(optimizer) # Update model weights
                    grad_scaler.update() # Update the gradient scaler

                    epoch_loss += loss.item() * x.size(0) # Accumulate batch loss
                    correct += (outputs.argmax(1) == y).sum().item() # Count correct predictions

                scheduler1.step() # Step the OneCycleLR scheduler (per epoch)

                # --- Evaluation Step ---
                # Evaluate on validation set, update trainer's subject metrics
                val_acc, val_loss, val_preds, val_targets, _ = evaluate_model(
                    model, val_loader, device, criterion, num_classes) # Pass num_classes
                # Evaluate on test set
                test_acc, test_loss, _, _, _ = evaluate_model(
                    model, test_loader, device, criterion=criterion, num_classes=num_classes) # Pass num_classes

                scheduler2.step(val_acc) # Step ReduceLROnPlateau scheduler (monitors val_acc)
                trainer.update_subject_metrics(test_subject_idx, val_acc, val_loss, val_targets) # Update trainer's metrics

                # --- Record Metrics for History ---
                history['epoch'].append(epoch)
                history['train_acc'].append(correct / len(current_epoch_subset) if len(current_epoch_subset) > 0 else 0.0) # Updated train_acc calculation
                history['val_acc'].append(val_acc)
                history['test_acc'].append(test_acc)
                history['loss'].append(epoch_loss / len(current_epoch_subset) if len(current_epoch_subset) > 0 else 0.0)
                history['val_loss'].append(val_loss)
                history['test_loss'].append(test_loss)
                history['lr'].append(optimizer.param_groups[0]['lr']) # Record current learning rate

                # Update best model based on validation accuracy
                if val_acc > best_val_acc:
                    best_val_acc = val_acc
                    best_model_state = model.state_dict() # Save model weights
                    best_epoch = epoch # Save the epoch index

            # --- End of Training Loop for a single num_cal_trials setting ---

            # Load the best model state if available before final evaluation and saving
            if best_model_state:
                model.load_state_dict(best_model_state)
                # Re-evaluate on the full test set using the best model
                final_test_acc, _, final_test_preds, final_test_targets, final_test_cm = evaluate_model(
                    model, test_loader, device, criterion=criterion, num_classes=num_classes)
            else:
                final_test_acc = 0.0 # Fallback if training failed to save any state
                final_test_cm = np.zeros((num_classes, num_classes)) # Default for failed runs

            # Store all collected results for this subject and calibration setting
            subject_results[f'{num_cal_trials}_cal'] = {
                'best_val_acc': best_val_acc,
                'best_test_acc': final_test_acc, # Use the final_test_acc from best model
                'best_epoch': best_epoch,
                'history': history, # Store the complete epoch-wise metrics history
                'confusion_matrix': final_test_cm # Store the TEST CM of the best model
            }

            # --- Save Results ---
            # Define the directory for results of this subject and calibration trial
            subject_cal_results_dir = f"{base_results_dir}/subject_{test_subject_idx+1}/cal_{num_cal_trials}"
            os.makedirs(subject_cal_results_dir, exist_ok=True) 

            # Save the detailed results dictionary (history, best metrics, CM)
            with open(f"{subject_cal_results_dir}/{num_cal_trials}_cal_results.pkl", "wb") as f:
                pickle.dump(subject_results[f'{num_cal_trials}_cal'], f)
            print(f"    Results data for Subject {test_subject_idx+1}, Cal {num_cal_trials} saved to {subject_cal_results_dir}/{num_cal_trials}_cal_results.pkl")

            # Save the best model weights
            if best_model_state:
                 torch.save(best_model_state, f"{subject_cal_results_dir}/best_model.pth")
                 print(f"    Best model weights for Subject {test_subject_idx+1}, Cal {num_cal_trials} saved to {subject_cal_results_dir}/best_model.pth")

            # Save learning curve plots
            plot_learning_curves(history, test_subject_idx + 1, num_cal_trials, save_dir=subject_cal_results_dir)
            # Save confusion matrix plot
            plot_confusion_matrix(
                final_test_cm, # test CM of the best model
                class_names, test_subject_idx + 1, num_cal_trials,
                save_dir=subject_cal_results_dir)
            print(f"    Plots for Subject {test_subject_idx+1}, Cal {num_cal_trials} saved.")

        all_results.append(subject_results) # Add current subject's results 

    # --- 5. Summary Across All Subjects and Calibration Trials ---
    summary = []
    for n_cal in num_cal_trials_list:
        # Collect best validation and test accuracies across all subjects for current cal_trials
        val_accs = [res[f'{n_cal}_cal']['best_val_acc'] for res in all_results if f'{n_cal}_cal' in res]
        test_accs = [res[f'{n_cal}_cal']['best_test_acc'] for res in all_results if f'{n_cal}_cal' in res]

        if val_accs: # Ensure there are results to summarize for this calibration trial setting
            summary.append({
                'num_cal_trials': n_cal,
                'mean_val_acc': np.mean(val_accs),
                'std_val_acc': np.std(val_accs),
                'mean_test_acc': np.mean(test_accs),
                'std_test_acc': np.std(test_accs)
            })

    summary_df = pd.DataFrame(summary) 
    # Save overall calibration summary CSV
    summary_df.to_csv(f"{base_results_dir}/calibration_summary_datadriven_cl.csv", index=False)
    print(f"\nOverall calibration summary saved to {base_results_dir}/calibration_summary_datadriven_cl.csv")

    # Plot overall summary of calibration trials effect
    plt.figure(figsize=(12, 6))
    plt.errorbar(summary_df['num_cal_trials'], summary_df['mean_test_acc'],
                 yerr=summary_df['std_test_acc'], fmt='-o', capsize=5, label='Mean Test Accuracy')
    plt.errorbar(summary_df['num_cal_trials'], summary_df['mean_val_acc'],
                 yerr=summary_df['std_val_acc'], fmt='--x', capsize=5, label='Mean Validation Accuracy')
    plt.xlabel('Number of Calibration Trials')
    plt.ylabel('Accuracy')
    plt.title('Model with Data-Driven Curriculum Learning vs Calibration Trials')
    plt.legend()
    plt.grid(True)
    # Save overall calibration effect plot
    plt.savefig(f"{base_results_dir}/calibration_trials_effect_datadriven_cl.png")
    plt.close()
    print(f"Overall calibration effect plot saved to {base_results_dir}/calibration_trials_effect_datadriven_cl.png")

    print("\n--- Training and evaluation pipeline complete ---")


if __name__ == "__main__":
    main()
