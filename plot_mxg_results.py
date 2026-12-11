import torch

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.manifold import TSNE
from sklearn.preprocessing import MinMaxScaler
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
import pandas as pd
from sklearn.base import ClassifierMixin
from sklearn.utils import all_estimators
import pickle
# from statsmodels.stats.anova import AnovaRM
# from itertools import combinations
# from scipy.stats import ttest_rel
# from scipy.stats import ttest_1samp
import os
import warnings
warnings.filterwarnings("ignore")

# %% Figure 2A: Plot Single subject tsne distribution
# please contact the corresponding author tsne_user0_features_labels.npz. 
data = np.load("derivatives/tsne_user0_features_labels.npz")

X = data["X"]
y = data["y"]

lda = LinearDiscriminantAnalysis()
X_lda = lda.fit_transform(X, y)

scaler = MinMaxScaler()
feat = scaler.fit_transform(X_lda)

tsne_model = TSNE(n_components=2, perplexity=15, init='pca', metric = 'correlation', random_state=42)
embedding = tsne_model.fit_transform(feat)

unique_labels = np.unique(y)
palette = sns.color_palette("tab20", len(unique_labels))  # Color scheme
label_texts = ['Call Mom', 'Clear Notification', 'Clear Calendar', 'Close Camera',
       'Decrease Volume', 'Increase Volume', 'Join Meeting', 'Leave Call',
       'Lock Screen', 'Mute Microphone', 'Open Camera', 'Play Music']
plt.figure(figsize=(10, 10))

for i, label in enumerate(unique_labels):
    indices = y == label
    subset = embedding[indices]  

    plt.scatter(
        subset[:, 0], subset[:, 1], 
        color=palette[i], label=f'{label_texts[i]}', 
        s=30, linewidths=1, alpha=1
    )

# Aesthetics
plt.title('Clustering of Silent Speech Commands', fontsize=26, fontweight='bold', pad=20)
plt.xlabel('t-SNE 1', fontsize=20, fontweight='bold')
plt.ylabel('t-SNE 2', fontsize=20, fontweight='bold')
plt.legend(fontsize=20, loc='center left', bbox_to_anchor=(1, 0.5))
plt.grid(False)
plt.xticks(fontsize=20)
plt.yticks(fontsize=20)

plt.tight_layout()

plt.show()

# %% Figure 2B: Plot User Dependent confusion matrix

data = np.load(
    "derivatives/performance_metrics_user_dependent_final.npz",
    allow_pickle=True
)
performance_metrics = data['performance_metrics'].item()

labels = [
    "Call Mom", "Clear Notification", "Clear Calendar", "Close Camera",
    "Decrease Volume", "Increase Volume", "Join Meeting", "Leave Call",
    "Lock Screen", "Mute Microphone", "Open Camera", "Play Music"
]
best_conf_matrices = []

for subject in performance_metrics:
    best_idx = np.argmax(performance_metrics[subject]["acc"])
    best_conf_matrices.append(
        performance_metrics[subject]["conf_matrix"][best_idx]
    )

avg_conf_matrix = np.mean(best_conf_matrices, axis=0)

norm_conf_matrix = avg_conf_matrix / avg_conf_matrix.sum(axis=1, keepdims=True)

# Plot
plt.figure(figsize=(10, 10))
ax = sns.heatmap(
    norm_conf_matrix,
    annot=True,
    fmt=".2f",
    cmap="Blues",
    cbar=True,
    square=True,
    xticklabels=labels,
    yticklabels=labels,
    annot_kws={"size": 15},
    cbar_kws={"shrink": 0.75}
)

# Axis formatting
ax.set_xticklabels(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")
ax.set_yticklabels(ax.get_yticklabels(), rotation=0)

# Grid lines
ax.hlines(range(len(labels) + 1), *ax.get_xlim(), color="white", linewidth=0.5)
ax.vlines(range(len(labels) + 1), *ax.get_ylim(), color="white", linewidth=0.5)

# Colorbar
cbar = ax.collections[0].colorbar
cbar.ax.tick_params(labelsize=20)
cbar.set_label("Classification Accuracy", fontsize=20)

plt.xticks(fontsize=20)
plt.yticks(fontsize=20)
plt.title("Confusion Matrix: User Dependent", fontsize=26, pad=20, fontweight="bold")
plt.xlabel("Predicted Label", fontsize=20, fontweight="bold")
plt.ylabel("True Label", fontsize=20, fontweight="bold")
plt.tight_layout()
plt.show()

# %% Figure 2C: Accuracy trend: Sensor Selection

metrics = np.load(
    "derivatives/performance_metrics_sensor_selection_final.npz",
    allow_pickle=True
)["performance_metrics"].item()

plt.style.use('seaborn-v0_8-whitegrid')
sns.set_theme(context='notebook', style='whitegrid',
              palette='deep', font_scale=1.2)

subjects = list(metrics.keys())
sensor_counts = list(range(1, 21))

plt.figure(figsize=(10, 10))
palette = sns.color_palette("tab10", len(subjects))

# Chance level (12 classes)
chance_level = 1 / 12
plt.axhline(chance_level, color='red', linewidth=2.5, alpha=0.8)
plt.text(
    20, chance_level + 0.02,
    f"Chance = {chance_level:.2f}",
    ha='right', va='bottom',
    fontsize=20, fontweight='bold', color='red',
    bbox=dict(facecolor='white', edgecolor='red', alpha=0.9)
)

# Plot individual subjects
for i, subj in enumerate(subjects):
    acc = list(metrics[subj]["acc"])
    if len(acc) < len(sensor_counts):
        acc += [np.nan] * (len(sensor_counts) - len(acc))

    plt.plot(
        sensor_counts, acc,
        color=palette[i],
        linestyle='--',
        linewidth=1,
        marker='o',
        alpha=0.4,
        label=f'User {i+1} (max={np.nanmax(acc):.2f})'
    )

# Group mean
mean_acc = [
    np.nanmean([
        metrics[subj]["acc"][cnt - 1]
        for subj in subjects
        if cnt <= len(metrics[subj]["acc"])
    ])
    for cnt in sensor_counts
]

plt.plot(
    sensor_counts, mean_acc,
    color='black',
    linewidth=3,
    marker='o',
    markersize=10,
    label='Group Mean'
)

# Formatting
plt.xlabel("Number of Optimal Sensors", fontsize=20, fontweight='bold')
plt.ylabel("Classification Accuracy", fontsize=20, fontweight='bold')
plt.title(
    "Accuracy Trend with Optimal Sensor Selection",
    fontsize=26, fontweight='bold', pad=26
)

plt.ylim(0, 1.05)
plt.xlim(0.5, 20.5)
plt.xticks(sensor_counts)
plt.grid(True, linestyle='--', alpha=0.5)
plt.xticks(fontsize=20)
plt.yticks(fontsize=20)

# Annotate mean (odd sensor counts)
for i, cnt in enumerate(sensor_counts):
    if cnt % 2 == 1 and not np.isnan(mean_acc[i]):
        plt.annotate(
            f'{mean_acc[i]:.2f}',
            (cnt, mean_acc[i]),
            textcoords='offset points',
            xytext=(0, 10),
            ha='center',
            fontsize=20,
            bbox=dict(boxstyle='round', fc='none', alpha=0.8)
        )

legend = plt.legend(
    bbox_to_anchor=(0.98, 0.2),
    loc='lower right',
    fontsize=20,
    frameon=True
)
legend.get_frame().set_edgecolor('black')

plt.tight_layout()
plt.show()
 

#%% Figure 2D: Frequency comparison

labels = [
    "Call Mom", "Clear Notification", "Clear Calendar", "Close Camera", 
    "Decrease Volume", "Increase Volume", "Join Meeting", "Leave Call",
    "Lock Screen", "Mute Microphone", "Open Camera", "Play Music"
]

data = np.load("derivatives/performance_metrics_SS_50Hz.npz", allow_pickle=True)
performance_metrics = data['performance_metrics'].item()
num_subjects = len(performance_metrics)
best_acc_conf_matrices = []
best_accuracies = []
for subject in range(num_subjects):
    best_acc_idx = np.argmax(performance_metrics[subject]["acc"])
    best_accuracies.append(performance_metrics[subject]["acc"][best_acc_idx])
acc_50 = np.sort(best_accuracies)[:1:-1]

data = np.load("derivatives/performance_metrics_SS_50-100.npz", allow_pickle=True)
performance_metrics = data['performance_metrics'].item()
num_subjects = len(performance_metrics)
best_acc_conf_matrices = []
best_accuracies = []
for subject in range(num_subjects):
    best_acc_idx = np.argmax(performance_metrics[subject]["acc"])
    best_accuracies.append(performance_metrics[subject]["acc"][best_acc_idx])
acc_100 = np.sort(best_accuracies)[:1:-1]

data = np.load("derivatives/performance_metrics_SS_100-200.npz", allow_pickle=True)
performance_metrics = data['performance_metrics'].item()
num_subjects = len(performance_metrics)
best_acc_conf_matrices = []
best_accuracies = []
for subject in range(num_subjects):
    best_acc_idx = np.argmax(performance_metrics[subject]["acc"])
    best_accuracies.append(performance_metrics[subject]["acc"][best_acc_idx])
acc_200 = np.sort(best_accuracies)[:1:-1]

data = np.load("derivatives/performance_metrics_SS_200-300.npz", allow_pickle=True)
performance_metrics = data['performance_metrics'].item()
num_subjects = len(performance_metrics)
best_acc_conf_matrices = []
best_accuracies = []
for subject in range(num_subjects):
    best_acc_idx = np.argmax(performance_metrics[subject]["acc"])
    best_accuracies.append(performance_metrics[subject]["acc"][best_acc_idx])
acc_300 = np.sort(best_accuracies)[:1:-1]

data = np.load("derivatives/performance_metrics_SS_300Hz.npz", allow_pickle=True)
performance_metrics = data['performance_metrics'].item()
num_subjects = len(performance_metrics)
best_acc_conf_matrices = []
best_accuracies = []
for subject in range(num_subjects):
    best_acc_idx = np.argmax(performance_metrics[subject]["acc"])
    best_accuracies.append(performance_metrics[subject]["acc"][best_acc_idx])
acc_all = np.sort(best_accuracies)[:1:-1]

acc_list = [acc_50, acc_100, acc_200, acc_300, acc_all]
freq_labels = ['1-50 Hz', '50-100 Hz', '100-200 Hz', '200-300 Hz', '1-300 Hz']

data = {
    'Accuracy': np.concatenate(acc_list),
    'Frequency Range': np.repeat(freq_labels, 9),
    'Subject': np.tile([f'User {i+1}' for i in range(9)], len(freq_labels))
}
df = pd.DataFrame(data)
means = [np.mean(acc) for acc in acc_list]

plt.figure(figsize=(10,10))
sns.violinplot(x='Frequency Range', y='Accuracy', data=df, inner=None, palette='Set3', cut=0, linewidth=1.2)

markers = ['o', 's', 'D', '^', 'v', '<', '>', 'P', 'X']
colors = sns.color_palette('Dark2', 9)

for idx, subj in enumerate(df['Subject'].unique()):
    subj_data = df[df['Subject'] == subj]
    plt.scatter(x=[freq_labels.index(fr) for fr in subj_data['Frequency Range']], 
                y=subj_data['Accuracy'], 
                label=subj, 
                marker=markers[idx], 
                edgecolor='black', 
                color=colors[idx],
                s=70,
                alpha=0.8)

plt.scatter(range(len(freq_labels)), means, 
            label='Mean', 
            marker='*', 
            color='red', 
            s=250, 
            edgecolor='black', 
            linewidth=1.5,
            zorder=5)
chance_level = 1/12 
chance_text = f"Chance ({chance_level:.1})"

plt.axhline(y=chance_level, color='red', linestyle='-', 
            linewidth=2.5, alpha=0.8, zorder=1)
plt.text(x=4.5, y=chance_level+0.02, s=chance_text,
         color='red', va='bottom', ha='right',
         fontsize=20, fontweight='bold',
         bbox=dict(facecolor='white', alpha=0.8, edgecolor='red', pad=4))


plt.title('User Dependent: Accuracy vs Frequency Range', fontsize=26, pad=20, fontweight='bold')
plt.ylabel('Classification Accuracy', fontsize=20, fontweight='bold')
plt.xlabel('Frequency Range', fontsize=20, fontweight = 'bold')
plt.ylim(0, 1.05)
plt.yticks(np.arange(0, 1.1, 0.1))
plt.grid(axis='both', linestyle='--', alpha=0.5)

legend = plt.legend(bbox_to_anchor=(0.99, 0.2), loc='lower right', 
                    frameon=True, framealpha=1, fontsize=20)
legend.get_frame().set_edgecolor('black')
plt.xticks(fontsize=20)
plt.yticks(fontsize=20)
plt.tight_layout()
plt.show()

# # Stats - Uncomment for statistical analysis results
# acc_array = np.array(acc_list)
# df = pd.DataFrame({
#     'user': np.tile(np.arange(9), 5),
#     'condition': np.repeat(['50', '100', '200', '300', 'all'], 9),
#     'accuracy': acc_array.flatten()
# })

# anova = AnovaRM(df, 'accuracy', 'user', within=['condition'])
# res = anova.fit()
# print(res)

# pairs = list(combinations(range(5), 2))
# p_values = []
# t_stats = []
# for i, j in pairs:
#     t_stat, p = ttest_rel(acc_array[i], acc_array[j])
#     p_values.append((i, j, p))
#     t_stats.append((i, j, t_stat))

# # Bonferroni correction
# alpha = 0.05
# corrected_alpha = alpha / len(pairs)
# significant = [(i, j, p) for i, j, p in p_values if p < corrected_alpha]

# chance_level = 0.083
# results = []

# for i, acc in enumerate(acc_list):
#     t_stat, p_val = ttest_1samp(acc, chance_level)
#     results.append({
#         'Condition': ['50', '100', '200', '300', 'all'][i],
#         'Mean Accuracy': np.mean(acc),
#         't-Statistic': t_stat,
#         'p-Value': p_val,
#         'Significant (p < 0.05)': p_val < 0.05
#     })

# df_results = pd.DataFrame(results)
# print(df_results)




# %% Figure 3A: Plot distribution all subjects
# Please contact the corresponding author to get all_subjects_features_labels.npz 
data = np.load(
    "derivatives/all_subjects_features_labels.npz",
    allow_pickle=True
)

X = data["X"]
y = data["y"]

lda = LinearDiscriminantAnalysis()
X_lda = lda.fit_transform(X, y)

scaler = MinMaxScaler()
feat = scaler.fit_transform(X_lda)

tsne_model = TSNE(n_components=2, perplexity=1000, init='pca', metric = 'correlation', random_state=42)
embedding = tsne_model.fit_transform(feat)

unique_labels = np.unique(y)
color_map = plt.colormaps["tab20"].resampled(len(unique_labels))
plt.figure(figsize=(10, 8))
for i, label in enumerate(unique_labels):
    indices = y == label
    plt.scatter(embedding[indices, 0], embedding[indices, 1], color=color_map(i), label=f'{label_texts[i]}', s=20, linewidths=1.5, alpha=0.8)

plt.title('Distribution of Silent Speech Commands', fontsize = 16)
plt.xlabel('t-SNE 1', fontsize = 14)
plt.ylabel('t-SNE 2', fontsize = 14)
plt.legend(fontsize=10, frameon=True, shadow=True)
plt.show()

# %%  Figure 3B: User Independent: Curriculum Learning

def plot_user_independent_CL(
    npz_path="user_independent_CL.npz",
    selected_trials=[1, 5, 10, 15, 20]
):

    data = np.load(npz_path, allow_pickle=True)

    combined_df = pd.DataFrame({
        'Subject': data['Subject'],
        'Calibration Trials': data['CalibrationTrials'],
        'Accuracy': data['Accuracy'],
        'Type': data['Type'],
    })

    mean_acc = pd.DataFrame({
        'Calibration Trials': data['mean_CalibrationTrials'],
        'Accuracy': data['mean_Accuracy'],
        'Accuracy_pct': data['mean_Accuracy_pct'],
        'Type': data['mean_Type'],
    })

    plt.figure(figsize=(12, 10))
    sns.set_style("whitegrid")

    palette = {'Validation': '#4C72B0', 'Test': '#DD8452'}

    sns.stripplot(
        data=combined_df,
        x='Calibration Trials',
        y='Accuracy',
        hue='Type',
        dodge=True,
        jitter=0.25,
        palette=palette,
        size=6,
        alpha=0.6,
        linewidth=0.3,
        edgecolor='gray'
    )

    sns.violinplot(
        data=combined_df,
        x='Calibration Trials',
        y='Accuracy',
        hue='Type',
        split=True,
        inner=None,
        palette=palette,
        cut=0,
        alpha=0.1,
        linewidth=0
    )

    cal_trial_labels = sorted(combined_df['Calibration Trials'].unique())
    x_positions = np.arange(len(cal_trial_labels))

    for acc_type, color in palette.items():
        type_data = mean_acc[mean_acc['Type'] == acc_type].sort_values('Calibration Trials')

        y_vals = type_data['Accuracy'].values
        text_y = y_vals + (0.065 if acc_type == 'Validation' else -0.065)

        x_vals = [x_positions[cal_trial_labels.index(ct)] 
                  for ct in type_data['Calibration Trials']]

        plt.plot(
            x_vals, y_vals,
            color=color, linestyle='--',
            linewidth=2.5, alpha=0.7, zorder=5
        )

        plt.scatter(
            x_vals, y_vals,
            s=180, marker='D', color=color,
            edgecolor='black', linewidth=1.2, zorder=10
        )

        for trial in selected_trials:
            if trial in type_data['Calibration Trials'].values:
                idx = list(type_data['Calibration Trials']).index(trial)
                plt.text(
                    x_vals[idx], text_y[idx],
                    f"{type_data.iloc[idx]['Accuracy_pct']}%",
                    ha='center', va='center',
                    fontsize=20, fontweight='bold',
                    color=color,
                    bbox=dict(
                        facecolor='white',
                        alpha=0.9,
                        edgecolor=color,
                        boxstyle='round,pad=0.2'
                    )
                )

    plt.title(
        'User Independent: Performance with Curriculum Learning',
        fontsize=26, fontweight='bold', pad=20
    )
    plt.xlabel('Number of Calibration Trials', fontsize=20, fontweight='bold')
    plt.ylabel('Accuracy', fontsize=20, fontweight='bold')

    plt.ylim(0, 1)
    plt.yticks(np.arange(0, 1.1, 0.1), fontsize=20)
    plt.xticks(x_positions, cal_trial_labels, fontsize=20)

    plt.grid(True, linestyle='--', alpha=0.5)

    diamond_validation = plt.Line2D(
        [], [], color=palette['Validation'], marker='D',
        linestyle='None', markersize=12,
        markeredgecolor='black', label='Validation'
    )

    diamond_test = plt.Line2D(
        [], [], color=palette['Test'], marker='D',
        linestyle='None', markersize=12,
        markeredgecolor='black', label='Test'
    )

    plt.legend(
        handles=[diamond_validation, diamond_test],
        fontsize=20, framealpha=0.9,
        loc='lower right'
    )

    plt.tight_layout()
    plt.show()

    return combined_df, mean_acc

combined_df, mean_acc = plot_user_independent_CL()



# %% Figure 4D: Confusion Matrix: Silent Speech - Headphone/neckband - Words

results_file = os.path.join(
    "derivatives",
    "silent_user_dependent_all_clf_neckband_words.npz", # change to silent_user_dependent_all_clf_nheadphone_words.npz for headphone
)

with np.load(results_file, allow_pickle=True) as data:
    performance_metrics = data["performance_metrics"].item()
    subject_names = data["subject_names"].tolist()

# Desired order shown in the figure
display_labels = [
    "aba",
    "ada",
    "aga",
    "aka",
    "doe",
    "goat",
    "had",
    "heed",
    "hood",
    "kale",
    "tail",
]


internal_labels = np.unique(display_labels).tolist()

reorder_indices = [
    internal_labels.index(label)
    for label in display_labels
]

subject_indices = sorted({
    subject
    for subject, classifier_name in performance_metrics
})

best_confusion_matrices = []

for subject in subject_indices:

    subject_results = [
        (classifier_name, metrics)
        for (subject_index, classifier_name), metrics
        in performance_metrics.items()
        if (
            subject_index == subject
            and metrics.get("status", "completed") == "completed"
            and np.isfinite(metrics["acc"])
        )
    ]

    if not subject_results:
        print(f"Subject {subject}: no valid classifier results")
        continue

    best_classifier, best_metrics = max(
        subject_results,
        key=lambda item: item[1]["acc"],
    )

    confusion_matrix_subject = np.asarray(
        best_metrics["confmat"],
        dtype=float,
    )

    # Convert from np.unique(y) order to the desired figure order
    confusion_matrix_subject = confusion_matrix_subject[
        np.ix_(reorder_indices, reorder_indices)
    ]

    best_confusion_matrices.append(confusion_matrix_subject)

    subject_name = (
        subject_names[subject]
        if subject < len(subject_names)
        else f"Subject {subject}"
    )

    print(
        f"{subject_name}: {best_classifier} | "
        f"accuracy = {best_metrics['acc']:.4f}"
    )

# SUM AND NORMALIZE ACROSS SUBJECTS

summed_confusion_matrix = np.sum(
    best_confusion_matrices,
    axis=0,
)

row_sums = summed_confusion_matrix.sum(
    axis=1,
    keepdims=True,
)

normalized_confusion_matrix = np.divide(
    summed_confusion_matrix,
    row_sums,
    out=np.zeros_like(summed_confusion_matrix),
    where=row_sums != 0,
)

# 5. PLOT

fig, ax = plt.subplots(figsize=(8, 7))

heatmap = sns.heatmap(
    normalized_confusion_matrix,
    annot=True,
    fmt=".2f",
    cmap="Blues",
    vmin=0,
    vmax=1,
    cbar=True,
    square=True,
    linewidths=0.5,
    linecolor="white",
    xticklabels=display_labels,
    yticklabels=display_labels,
    annot_kws={"size": 14},
    cbar_kws={"shrink": 0.98},
    ax=ax,
)

ax.set_xticklabels(
    ax.get_xticklabels(),
    rotation=45,
    ha="right",
    rotation_mode="anchor",
    fontsize=20,
)

ax.set_yticklabels(
    ax.get_yticklabels(),
    rotation=0,
    fontsize=20,
)

colorbar = heatmap.collections[0].colorbar
colorbar.ax.tick_params(labelsize=20)
colorbar.set_label(
    "Classification Accuracy",
    fontsize=20,
    fontweight="bold",
)

accuracy = (
    np.trace(summed_confusion_matrix)
    / np.sum(summed_confusion_matrix)
)

ax.set_title(
    f"OPM Neckband | Accuracy = {accuracy:.1%}",
    fontsize=20,
    pad=15,
    fontweight="bold",
)

ax.set_xlabel(
    "Predicted Label",
    fontsize=20,
    fontweight="bold",
)

ax.set_ylabel(
    "True Label",
    fontsize=20,
    fontweight="bold",
)


plt.tight_layout(rect=[0.03, 0.02, 1, 0.97])

figure_file = os.path.join(
    "Figures",
    "silent_speech_headphone_words_confmat.png",
)

# plt.savefig(
#     figure_file,
#     dpi=600,
#     bbox_inches="tight",
# )

plt.show()

# print(f"\nFigure saved to:\n{figure_file}")


# %% Fig. 4g Confusion Matrix: Silent Speech - Aichi Neckband - Words


# 1. LOAD RESULTS

results_file = os.path.join(
    "derivatives",
    "all_performance_silent_necklace.pkl",
)

with open(results_file, "rb") as file:
    silent_data = pickle.load(file)[0]

conf_matrix = np.asarray(
    silent_data["conf_matrix"],
    dtype=float,
)


# 2. LABEL ORDER

display_labels = [
    "aba",
    "ada",
    "aga",
    "aka",
    "doe",
    "goat",
    "had",
    "heed",
    "hood",
    "kale",
    "tail",
    "Rest",
]

if conf_matrix.shape != (
    len(display_labels),
    len(display_labels),
):
    raise ValueError(
        f"Confusion matrix shape is {conf_matrix.shape}, "
        f"but {len(display_labels)} labels were provided."
    )


# 3. REMOVE REST

rest_index = display_labels.index("Rest")

keep_indices = [
    index
    for index in range(len(display_labels))
    if index != rest_index
]

conf_matrix = conf_matrix[
    np.ix_(keep_indices, keep_indices)
]

display_labels = [
    label
    for label in display_labels
    if label != "Rest"
]


# 4. NORMALIZE AND CALCULATE ACCURACY

row_sums = conf_matrix.sum(
    axis=1,
    keepdims=True,
)

normalized_confusion_matrix = np.divide(
    conf_matrix,
    row_sums,
    out=np.zeros_like(conf_matrix, dtype=float),
    where=row_sums != 0,
)

total_trials = np.sum(conf_matrix)

accuracy = (
    np.trace(conf_matrix) / total_trials
    if total_trials > 0
    else np.nan
)


# 5. PLOT

fig, ax = plt.subplots(figsize=(8, 7))

heatmap = sns.heatmap(
    normalized_confusion_matrix,
    annot=True,
    fmt=".2f",
    cmap="Blues",
    vmin=0,
    vmax=1,
    cbar=True,
    square=True,
    linewidths=0.5,
    linecolor="white",
    xticklabels=display_labels,
    yticklabels=display_labels,
    annot_kws={"size": 14},
    cbar_kws={"shrink": 0.98},
    ax=ax,
)

ax.set_xticklabels(
    ax.get_xticklabels(),
    rotation=45,
    ha="right",
    rotation_mode="anchor",
    fontsize=20,
)

ax.set_yticklabels(
    ax.get_yticklabels(),
    rotation=0,
    fontsize=20,
)

colorbar = heatmap.collections[0].colorbar
colorbar.ax.tick_params(labelsize=13)

colorbar.set_label(
    "Classification Accuracy",
    fontsize=20,
    fontweight="bold",
)

ax.set_title(
    f"Aichi Neckband | Accuracy = {accuracy:.1%} (Unshielded)",
    fontsize=20,
    pad=15,
    fontweight="bold",
)

ax.set_xlabel(
    "Predicted Label",
    fontsize=20,
    fontweight="bold",
)

ax.set_ylabel(
    "True Label",
    fontsize=20,
    fontweight="bold",
)


# 6. SAVE AND DISPLAY

figures_directory = "Figures"

os.makedirs(
    figures_directory,
    exist_ok=True,
)

figure_file = os.path.join(
    figures_directory,
    "silent_speech_aichi_neckband_words_confmat.png",
)

plt.tight_layout(
    rect=[0.03, 0.02, 1, 0.97],
)

# plt.savefig(
#     figure_file,
#     dpi=600,
#     bbox_inches="tight",
# )

plt.show()

# print(f"\nFigure saved to:\n{figure_file}")


# %% Figure S1: Comparison of classifiers: User Dependent

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.base import ClassifierMixin
from sklearn.utils import all_estimators

acc_clf = np.load("derivatives/acc_clf_final.npz")['acc_clf']
markers = ['o', 's', 'v', '^', 'D', 'P', '*', 'X', '<']

all_classifiers = {}
excluded_classifiers = {
    "CategoricalNB", "ComplementNB", "MultinomialNB", 
    "DummyClassifier", "LabelPropagation", "LabelSpreading",
    "RadiusNeighborsClassifier","QuadraticDiscriminantAnalysis","SelfTrainingClassifier",
}

for name, clf in all_estimators(type_filter="classifier"):
    if name in excluded_classifiers:
        continue  
    try:
        instance = clf()
        if hasattr(instance, "max_iter"):
            instance.set_params(max_iter=1000)
            
        if isinstance(instance, ClassifierMixin) and "base_estimator" not in clf().get_params():
            all_classifiers[name] = instance
    except Exception:
        pass 

classifier_names = list(all_classifiers.keys())
df = pd.DataFrame(acc_clf, index=[f"User {i+1}" for i in range(9)], columns=classifier_names)
df_long = df.reset_index().melt(id_vars='index', var_name='Classifier', value_name='Accuracy')
df_long.rename(columns={'index': 'Subject'}, inplace=True)

plt.figure(figsize=(12,10))

sns.violinplot(x="Classifier", y="Accuracy", data=df_long, inner=None, color=".85")

sns.pointplot(
    x="Classifier", y="Accuracy", data=df_long,
    estimator=np.mean,
    errorbar=None,               
    color="black",
    linestyle="none",           
    markers="X",
    markersize=10,               
    err_kws={"linewidth": 0}       
)

for i, subject in enumerate(df.index):
    subj_data = df.loc[subject]
    x = np.arange(len(classifier_names))
    y = subj_data.values
    plt.scatter(x, y, marker=markers[i], label=subject, s=20, alpha=0.7)

plt.xticks(ticks=np.arange(len(classifier_names)), labels=classifier_names, rotation=45, ha='right')
plt.title("Comparison of Classifier Accuracies: User Dependent", fontsize=26, fontweight='bold')
plt.xlabel("Classifier", fontsize=20, fontweight='bold')
plt.ylabel("Accuracy", fontsize=20, fontweight='bold')
plt.xticks(fontsize=16)
plt.yticks(fontsize=16)
plt.grid(True, linestyle="--", alpha=0.5)
legend = plt.legend(fontsize=16, loc='center left', bbox_to_anchor=(1, 0.5))

legend.get_frame().set_edgecolor('black')
plt.tight_layout()
plt.show()

# %% Figure S2-B: acc x location

acc_loc = np.load("derivatives/acc_loc.npz")['acc_loc']

metrics = np.load(
    "derivatives/performance_metrics_user_dependent_final.npz",
    allow_pickle=True
)["performance_metrics"].item()

subjects = list(metrics.keys())  
num_subjects = len(subjects)

acc_optim7 = []
acc_optim_all = []

for subj in subjects:
    acc_optim7.append(metrics[subj]["acc"][6])      # Optim-7
    acc_optim_all.append(np.max(metrics[subj]["acc"]))

acc_optim7 = np.array(acc_optim7)
acc_optim_all = np.array(acc_optim_all)

acc_comp = np.array([
    acc_loc[:, -2],      
    acc_loc[:, -1],        
    acc_optim7             #
])

loc_labels = ['Ear', 'Face', 'FS7']

df = pd.DataFrame({
    'Accuracy': np.concatenate(acc_comp),
    'loc': np.repeat(loc_labels, num_subjects),
    'Subject': np.tile([f'User {i+1}' for i in range(num_subjects)], len(loc_labels))
})

means = np.mean(acc_comp, axis=1)

plt.figure(figsize=(8, 6))
sns.violinplot(
    x='loc', y='Accuracy',
    data=df,
    inner=None,
    palette='Set3',
    cut=0,
    linewidth=1.2
)

markers = ['o', 's', 'D', '^', 'v', '<', '>', 'P', 'X']
colors = sns.color_palette('Dark2', num_subjects)

for idx, subj in enumerate(df['Subject'].unique()):
    subj_data = df[df['Subject'] == subj]
    plt.scatter(
        x=[loc_labels.index(l) for l in subj_data['loc']],
        y=subj_data['Accuracy'],
        marker=markers[idx],
        color=colors[idx],
        edgecolor='black',
        s=70,
        alpha=0.8,
        label=subj
    )

plt.scatter(
    range(len(loc_labels)),
    means,
    marker='*',
    color='red',
    s=250,
    edgecolor='black',
    linewidth=1.5,
    label='Mean',
    zorder=5
)

plt.title('User Dependent: Accuracy vs Sensor Location', fontsize=16, pad=20, fontweight='bold')
plt.ylabel('Classification Accuracy', fontsize=14, fontweight='bold')
plt.xlabel('Sensor Location', fontsize=14, fontweight='bold')
plt.ylim(0.5, 1.05)
plt.yticks(np.arange(0.5, 1.1, 0.1))
plt.grid(axis='both', linestyle='--', alpha=0.5)

legend = plt.legend(fontsize=14, loc='center left', bbox_to_anchor=(1, 0.5))
legend.get_frame().set_edgecolor('black')

plt.xticks(fontsize=14)
plt.yticks(fontsize=14)
plt.tight_layout()
plt.show()

#%% Figure S2-C: Sensor Ranking: Top 7 Sensors per User

data = np.load(
    "derivatives/performance_metrics_user_dependent_final.npz",
    allow_pickle=True
)
metrics = data["performance_metrics"].item()

# Fixed sensor order
sensor_order = [
    "Ear1", "Ear2", "Ear3",    
    "Ear4", "Ear5", "Ear6",    
    "Ear7",                   
    "Face1", "Face2", "Face3" 
    ]

subjects = list(metrics.keys())
num_subjects = len(subjects)

markers = ['o', 's', 'D', '^', 'v', '<', '>', 'P', 'X']
colors = sns.color_palette('Dark2', num_subjects)

subject_marker_map = {subj: markers[i] for i, subj in enumerate(subjects)}
subject_color_map = {subj: colors[i] for i, subj in enumerate(subjects)}
subject_display_map = {subj: f"User {i+1}" for i, subj in enumerate(subjects)}

subject_sensor_contributions = []

for subj in subjects:
    subj_metrics = metrics[subj]

    acc = subj_metrics["acc"][:7]       
    combo = subj_metrics["combo"][6]     

    acc_improvements = np.diff([0.0] + list(acc))

    sensor_weights = {}

    for step_idx, sensor_idx in enumerate(combo):
        sensor_label = sensor_order[sensor_idx % 10]

        improvement = acc_improvements[step_idx]

        step_rank_factor = 8 - (step_idx + 1)

        weighted_contribution = improvement + step_rank_factor
        sensor_weights[sensor_label] = sensor_weights.get(sensor_label, 0.0) + weighted_contribution

    for sensor, value in sensor_weights.items():
        subject_sensor_contributions.append({
            "Subject": subj,
            "User": subject_display_map[subj],
            "Sensor": sensor,
            "Contribution": value
        })

df_contributions = pd.DataFrame(subject_sensor_contributions)

df_contributions["Sensor"] = pd.Categorical(
    df_contributions["Sensor"],
    categories=sensor_order,
    ordered=True
)
df_contributions = df_contributions.sort_values("Sensor")

mean_contributions = df_contributions.groupby("Sensor")["Contribution"].mean()

plt.figure(figsize=(12, 8))
sns.violinplot(
    data=df_contributions,
    x="Sensor",
    y="Contribution",
    inner=None,
    color="lightgray"
)

for subj in subjects:
    user_data = df_contributions[df_contributions["Subject"] == subj]

    plt.scatter(
        x=user_data["Sensor"],
        y=user_data["Contribution"],
        marker=subject_marker_map[subj],
        color=subject_color_map[subj],
        s=100,
        edgecolor='black',
        alpha=0.9,
        label=subject_display_map[subj]
    )

for i, sensor in enumerate(sensor_order):
    plt.plot(
        [i - 0.2, i + 0.2],
        [mean_contributions[sensor]] * 2,
        color='red',
        lw=2,
        label="Mean" if i == 0 else ""
    )

plt.title("Sensor Ranking: Top 7 Sensors per User", fontsize=26, fontweight='bold')
plt.ylabel("Sensor Contribution Value [a.u.]", fontsize=20, fontweight='bold')
plt.xlabel("Sensor Location", fontsize=20, fontweight='bold')
plt.xticks(fontsize=20)
plt.yticks(fontsize=20)
plt.grid(True, axis="both", linestyle='--', alpha=0.5)

# Legend (sorted)
handles, labels = plt.gca().get_legend_handles_labels()
handles_labels = sorted(zip(handles, labels), key=lambda x: x[1])
handles, labels = zip(*handles_labels)
plt.legend(handles, labels, title="User", bbox_to_anchor=(1.02, 1), loc='upper left', fontsize=18)

plt.tight_layout()
plt.show()


#%% Figure S2-D: Individual Sensor Ranking: All Sensors
data = np.load(
    "derivatives/performance_metrics_user_dependent_final.npz",
    allow_pickle=True
)
metrics = data["performance_metrics"].item()

sensor_order = [
    "Ear1", "Ear2", "Ear3",    
    "Ear4", "Ear5", "Ear6",    
    "Ear7",                   
    "Face1", "Face2", "Face3" 
]

subjects = list(metrics.keys())
num_subjects = len(subjects)

markers = ['o', 's', 'D', '^', 'v', '<', '>', 'P', 'X']
colors = sns.color_palette('Dark2', num_subjects)

subject_marker_map = {subj: markers[i] for i, subj in enumerate(subjects)}
subject_color_map = {subj: colors[i] for i, subj in enumerate(subjects)}
subject_display_map = {subj: f"User {i+1}" for i, subj in enumerate(subjects)}

subject_sensor_contributions = []

for subj in subjects:
    subj_metrics = metrics[subj]
    acc = subj_metrics["acc"]
    combo = subj_metrics["combo"][19]  

    # Accuracy improvements per step
    acc_improvements = np.diff([0.0] + list(acc)) 

    sensor_weights = {}

    for step_idx, sensor_idx in enumerate(combo):
        sensor_name = sensor_idx % 10  
        sensor_label = sensor_order[sensor_name]

        improvement = acc_improvements[step_idx]

        step_rank_factor = 21 - (step_idx + 1)

        weighted_contribution = improvement + step_rank_factor
        sensor_weights[sensor_label] = sensor_weights.get(sensor_label, 0.0) + weighted_contribution

    for sensor, value in sensor_weights.items():
        subject_sensor_contributions.append({
            "Subject": subj,
            "User": subject_display_map[subj],
            "Sensor": sensor,
            "Contribution": value
        })

df_contributions = pd.DataFrame(subject_sensor_contributions)

df_contributions["Sensor"] = pd.Categorical(
    df_contributions["Sensor"],
    categories=sensor_order,
    ordered=True
)
df_contributions = df_contributions.sort_values("Sensor")

mean_contributions = df_contributions.groupby("Sensor")["Contribution"].mean()

plt.figure(figsize=(12, 8))
sns.violinplot(
    data=df_contributions,
    x="Sensor",
    y="Contribution",
    inner=None,
    color="lightgray"
)

for subj in subjects:
    user_label = subject_display_map[subj]
    user_data = df_contributions[df_contributions["Subject"] == subj]

    plt.scatter(
        x=user_data["Sensor"],
        y=user_data["Contribution"],
        marker=subject_marker_map[subj],
        color=subject_color_map[subj],
        s=100,
        edgecolor='black',
        alpha=0.9,
        label=user_label
    )

for i, sensor in enumerate(sensor_order):
    plt.plot(
        [i - 0.2, i + 0.2],
        [mean_contributions[sensor]] * 2,
        color='red',
        lw=2,
        label="Mean" if i == 0 else ""
    )

plt.title("Individual Sensor Ranking: All Sensors", fontsize=26, fontweight='bold')
plt.ylabel("Sensor Contribution Value [a.u.]", fontsize=20, fontweight='bold')
plt.xlabel("Sensor Location", fontsize=20, fontweight='bold')
plt.xticks(fontsize=20)
plt.yticks(fontsize=20)
plt.grid(True, axis='both', linestyle='--', alpha=0.5)

handles, labels = plt.gca().get_legend_handles_labels()
handles_labels = sorted(zip(handles, labels), key=lambda x: x[1])
handles, labels = zip(*handles_labels)
plt.legend(handles, labels, bbox_to_anchor=(1.02, 1), loc='upper left', fontsize=18)

plt.tight_layout()
plt.show()

# %% Figure S3: trial vs accuracy
acc_trial = np.load("derivatives/acc_trial_final.npz")['acc_trial']
acc_mean = np.mean(acc_trial, axis=0)

trial_counts = [5, 10, 15, 20, 25, 30, 35, 40]
n_subjects, n_trials = acc_trial.shape  # (11, 8)

plt.style.use('default')
plt.rcParams.update({
    'figure.facecolor': 'white',
    'axes.grid': True,
    'grid.color': '#e0e0e0',
    'grid.linestyle': '--',
    'font.family': 'Arial',
    'axes.titlesize': 14,
    'axes.labelsize': 14
})

fig, ax = plt.subplots()

x_pos = np.arange(n_trials)

violin_parts = ax.violinplot(
    [acc_trial[:,i] for i in range(n_trials)],
    positions=x_pos,
    widths=0.7,
    showmeans=False,
    showmedians=False
)

for pc in violin_parts['bodies']:
    pc.set_facecolor('#a6cee3')
    pc.set_edgecolor('none')
    pc.set_alpha(0.3)  

colors = sns.color_palette("husl", 9)
markers = ['o', 's', 'D', '^', 'v', 'p', '*', 'h', 'X']
marker_sizes = [60, 60, 60, 65, 65, 65, 70, 70, 70]  

for i in range(9):
    ax.scatter(x_pos, acc_trial[i],
               color=colors[i],
               marker=markers[i],
               s=marker_sizes[i],
               edgecolor='white',
               linewidth=1,
               alpha=0.9,
               label=f'User {i+1}', 
               zorder=10)

ax.plot(x_pos, acc_mean,
        color='k',
        marker='D',
        markersize=10,
        markeredgecolor='white',
        linewidth=2,
        linestyle = ':',
        label='Group Mean',
        zorder=15)

chance = 1/12
ax.axhline(chance, color='r', linestyle='--', linewidth=3, alpha=0.7)
ax.text(-0.4, chance+0.02, f'Chance ({chance:.2})',
        color='#666666', va='bottom', fontsize=14)

ax.set_title('Accuracy by Trial Count',
             pad=20, fontweight='bold')
ax.set_xlabel('Number of Trials', labelpad=10, fontsize=14, fontweight='bold')
ax.set_ylabel('Accuracy', labelpad=10, fontsize=14, fontweight='bold')
ax.set_xticks(x_pos)
ax.set_xticklabels(trial_counts)
ax.set_ylim(0, 1.05)
ax.set_xlim(-0.5, n_trials-0.5)
plt.legend(fontsize=14, loc='center left', bbox_to_anchor=(1, 0.5))
plt.xticks(fontsize=14)
plt.yticks(fontsize=14)

plt.tight_layout()
plt.show()

# %% Figure S4: Model learning Curves

def plot_calibration_learning_curves_CL(
    npz_path="derivatives/calibration_learning_curves_CL.npz",
    cal_trials_list=[5, 10, 15, 20],
):
    data = np.load(npz_path, allow_pickle=True)

    df = pd.DataFrame({
        "Subject": data["Subject"],
        "Calibration Trials": data["CalibrationTrials"],
        "Epoch": data["Epoch"],
        "Accuracy": data["Accuracy"],
        "Type": data["Type"],
    })

    sns.set_style("whitegrid")
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    axes = axes.ravel()

    line_styles = {"Train": "-", "Val": "--", "Test": ":"}
    colors = {"Train": "black", "Val": "#1f77b4", "Test": "#ff7f0e"}

    for idx, num_cal in enumerate(cal_trials_list):
        ax = axes[idx]

        plot_df = df[df["Calibration Trials"] == num_cal]
        if plot_df.empty:
            continue

        mean_df = (
            plot_df.groupby(["Epoch", "Type"])["Accuracy"]
            .mean()
            .reset_index()
        )
        std_df = (
            plot_df.groupby(["Epoch", "Type"])["Accuracy"]
            .std()
            .reset_index()
        )

        for acc_type in ["Train", "Val", "Test"]:
            m = mean_df[mean_df["Type"] == acc_type]
            s = std_df[std_df["Type"] == acc_type]

            ax.plot(
                m["Epoch"],
                m["Accuracy"],
                linestyle=line_styles[acc_type],
                color=colors[acc_type],
                linewidth=3,
                label=acc_type,
            )

            ax.fill_between(
                m["Epoch"],
                m["Accuracy"] - s["Accuracy"],
                m["Accuracy"] + s["Accuracy"],
                color=colors[acc_type],
                alpha=0.2,
            )

        ax.set_title(
            f"{num_cal} Calibration Trials",
            fontsize=14,
            fontweight="bold",
            pad=12,
        )
        ax.set_xlabel("Epoch", fontsize=14, fontweight="bold")
        ax.set_ylabel("Accuracy", fontsize=14, fontweight="bold")
        ax.set_xlim(1, 201)
        ax.set_ylim(0, 1.05)
        ax.grid(True, linestyle="--", alpha=0.5)
        ax.tick_params(axis="both", labelsize=14)

        if idx == 0:
            ax.legend(loc="upper left", fontsize=14)
        else:
            legend = ax.get_legend()
            if legend is not None:
                legend.remove()

    plt.tight_layout()
    plt.show()

plot_calibration_learning_curves_CL()

# %% Figure S5: Comparison of classifiers - Cross subject

acc_clf = np.load("derivatives/acc_clf_cross_subject_final.npz")['acc_clf']
markers = ['o', 's', 'v', '^', 'D', 'P', '*', 'X', '<']

all_classifiers = {}
excluded_classifiers = {
    "CategoricalNB", "ComplementNB", "MultinomialNB", 
    "DummyClassifier", "LabelPropagation", "LabelSpreading",
    "RadiusNeighborsClassifier", "SelfTrainingClassifier"
}

for name, clf in all_estimators(type_filter="classifier"):
    if name in excluded_classifiers:
        continue  
    try:
        instance = clf()
        if hasattr(instance, "max_iter"):
            instance.set_params(max_iter=1000)
            
        if isinstance(instance, ClassifierMixin) and "base_estimator" not in clf().get_params():
            all_classifiers[name] = instance
    except Exception:
        pass 

classifier_names = list(all_classifiers.keys())
df = pd.DataFrame(acc_clf, index=[f"User {i+1}" for i in range(9)], columns=classifier_names)
df_long = df.reset_index().melt(id_vars='index', var_name='Classifier', value_name='Accuracy')
df_long.rename(columns={'index': 'Subject'}, inplace=True)

plt.figure(figsize=(12,10))

sns.violinplot(x="Classifier", y="Accuracy", data=df_long, inner=None, color=".85")

sns.pointplot(
    x="Classifier", y="Accuracy", data=df_long, 
    estimator=np.mean, color="black", join=False,
    markers='X', scale=1.1, errwidth=0, ci=None
)

for i, subject in enumerate(df.index):
    subj_data = df.loc[subject]
    x = np.arange(len(classifier_names))
    y = subj_data.values
    plt.scatter(x, y, marker=markers[i], label=subject, s=20, alpha=0.7)
    
chance = 1/12
plt.axhline(chance, color='r', linestyle='--', linewidth=3, alpha=0.7)
plt.text(-0.4, chance-0.02, f'Chance ({chance:.2})',
        color='r', va='bottom', fontsize=16)

plt.xticks(ticks=np.arange(len(classifier_names)), labels=classifier_names, rotation=45, ha='right')
plt.title("Comparison of Classifier Accuracies: User Independent", fontsize=26, fontweight='bold')
plt.xlabel("Classifier", fontsize=20, fontweight='bold')
plt.ylabel("Accuracy", fontsize=20, fontweight='bold')
plt.xticks(fontsize=16)
plt.yticks(fontsize=16)
plt.grid(True, linestyle="--", alpha=0.5)
legend = plt.legend(fontsize=16, loc='center left', bbox_to_anchor=(1, 0.5))

legend.get_frame().set_edgecolor('black')

plt.tight_layout()
plt.show()

# %% Figure S6: Multiple CL methods



def plot_user_independent_multiple_CL(
    npz_path="derivatives/user_independent_multiple_CL.npz"
):
    
    data = np.load(npz_path, allow_pickle=True)
    combined_df = pd.DataFrame({
        "Subject": data["Subject"],
        "Calibration Trials": data["CalibrationTrials"],
        "Accuracy": data["Accuracy"],
        "Type": data["Type"]
    })

    mean_acc = combined_df.groupby(["Calibration Trials", "Type"], as_index=False)["Accuracy"].mean()

    plt.figure(figsize=(12, 10))
    sns.set_style("whitegrid")
    palette = sns.color_palette("Set2", n_colors=combined_df["Type"].nunique())

    cal_trial_labels = sorted(combined_df["Calibration Trials"].unique())
    x_positions = np.arange(len(cal_trial_labels))

    for i, label in enumerate(sorted(combined_df["Type"].unique())):
        type_data = mean_acc[mean_acc["Type"] == label].sort_values("Calibration Trials")
        if type_data.empty:
            continue

        x_vals = [x_positions[cal_trial_labels.index(ct)] for ct in type_data["Calibration Trials"]]
        y_vals = type_data["Accuracy"].values

        plt.plot(x_vals, y_vals, linestyle="--", linewidth=2.5, alpha=0.9,
                 color=palette[i], label=label)
        plt.scatter(x_vals, y_vals, s=160, marker="D", color=palette[i],
                    edgecolor="black", linewidth=1.1, zorder=10)

    # Reference lines
    plt.axhline(0.80, color="gray", linestyle=":", linewidth=2)
    plt.axhline(0.8595, color="black", linestyle="--", linewidth=2)
    plt.text(4, 0.864, "User-Dependent Accuracy", ha="right", va="bottom", fontsize=16, color="black")
    plt.axhline(0.083, color="red", linestyle="--", linewidth=2)
    plt.text(0.6, 0.088, "Chance", ha="right", va="bottom", fontsize=16, color="red")

    # Labels & Title
    plt.title("User-Independent Test Accuracy With Different Curriculum Learning Methods", pad=20,
              fontsize=24, fontweight="bold")
    plt.xlabel("Number of Calibration Trials", fontsize=20, fontweight="bold")
    plt.ylabel("Accuracy", fontsize=20, fontweight="bold")
    plt.ylim(0, 1)
    plt.yticks(np.arange(0, 1.1, 0.1), fontsize=16)
    plt.xticks(x_positions, cal_trial_labels, fontsize=16)
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.legend(title="", framealpha=0.9, fontsize=16)
    plt.tight_layout()
    plt.show()


# Plot
plot_user_independent_multiple_CL()


#%% Figure S7: Frequency comparison: User Independent


def plot_user_independent_frequency_data(npz_path="derivatives/user_independent_frequency_data.npz"):
    # Load data
    data = np.load(npz_path, allow_pickle=True)
    combined_df = pd.DataFrame({
        "Subject": data["Subject"],
        "Calibration Trials": data["CalibrationTrials"],
        "Frequency": data["Frequency"],
        "Accuracy": data["Accuracy"],
        "Type": data["Type"]
    })

    # Calculate mean accuracy per frequency
    mean_acc = combined_df.groupby(['Frequency', 'Calibration Trials', 'Type'], as_index=False)['Accuracy'].mean()
    mean_acc['Accuracy_pct'] = (mean_acc['Accuracy'] * 100).round(1)

    plt.figure()
    sns.set_style("whitegrid")

    freq_palette = {
        '1-50Hz': '#1f77b4',
        '50-100Hz': '#ff7f0e',
        '100-200Hz': '#2ca02c',
        '200-300Hz': '#d62728',
        '1-300Hz': '#9467bd'
    }

    for acc_type in ['Test']:
        plt.title('User-Independent Performance Across Frequency Ranges', fontsize=16, fontweight='bold')

        for freq in mean_acc['Frequency'].unique():
            freq_data = mean_acc[(mean_acc['Frequency'] == freq) & (mean_acc['Type'] == acc_type)]
            plt.plot(freq_data['Calibration Trials'], freq_data['Accuracy'],
                     label=freq, color=freq_palette[freq], linewidth=2.5)
            plt.scatter(freq_data['Calibration Trials'], freq_data['Accuracy'],
                        color=freq_palette[freq], s=100, edgecolor='white', linewidth=1)

        plt.xlabel('Number of Calibration Trials', fontsize=14, fontweight='bold')
        plt.ylabel('Accuracy', fontsize=14, fontweight='bold')
        plt.ylim(0, 1)
        plt.yticks(np.arange(0, 1.1, 0.1), fontsize=14)
        plt.xticks(np.arange(1, 21, 1), fontsize=14)

        # Chance level
        chance_level = 100/12 * 0.01
        plt.axhline(y=chance_level, color='red', linestyle='-', linewidth=2.5, alpha=0.8, zorder=1)
        plt.text(10, chance_level + 0.03, f"Chance ({chance_level:.2})", color='red', va='bottom', ha='right',
                 fontsize=14, fontweight='bold', bbox=dict(facecolor='white', alpha=0.8, edgecolor='red', pad=4))

        plt.grid(True, axis='both', linestyle="--", alpha=0.5)
        plt.legend(fontsize=12)
        plt.tight_layout()
        plt.show()

    return mean_acc

mean_acc = plot_user_independent_frequency_data()

