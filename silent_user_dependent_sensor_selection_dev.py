import os
import numpy as np
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.linear_model import RidgeClassifier
import warnings

from get_data import load_metadata, load_data, do_preprocessing, epoch_data, get_balanced_trials
from feature_extraction import extract_features

warnings.filterwarnings("ignore")

# -----------------------
# Paths and constants
# -----------------------
PARENT_DIR = "OPM_data"
dir_paths = [
    os.path.join(PARENT_DIR, d)
    for d in os.listdir(PARENT_DIR)
    if os.path.isdir(os.path.join(PARENT_DIR, d))
]

FS = 2000
bands = [[1, 50], [1, 100], [1, 150], [1, 200], [1, 250], [1, 300]]
onsets = np.arange(0, 1300, 100)  # in samples
cv = StratifiedKFold(n_splits=8, shuffle=True, random_state=42)

num_sensors = 20
sensors = list(range(num_sensors))
                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                      
# -----------------------
# Storage
# -----------------------
performance_metrics = {}

# =======================
# Subject loop
# =======================
for subject, dir_path in enumerate(dir_paths):
    print(f"\nProcessing Subject {subject + 1}/{len(dir_paths)}")

    conditions, duration, trial_duration, names = load_metadata(dir_path)
    data, fs, start, ts, label = load_data(dir_path)
    TS = ts - start[0]

    performance_metrics[subject] = {}

    # =======================
    # Band loop
    # =======================
    for band in bands:
        print(f"  Band: {band}")
        data_filt = do_preprocessing(data, FS, band, 'bandpass')
        trials, labels = epoch_data(data_filt, fs, label, TS, 1.5)
        trials, labels = get_balanced_trials(trials, labels)

        valid_idx = np.where(labels != '+')[0]
        trials, labels = trials[valid_idx], labels[valid_idx]

        performance_metrics[subject][tuple(band)] = {}

        # =======================
        # Onset loop
        # =======================
        for onset in onsets:
            print(f"    Onset: {onset} samples")

            best_sensors = []
            best_accuracy_per_sensor_count = []
            best_sensor_combinations = []
            best_confusion_matrices = []

            # =======================
            # Forward sensor selection
            # =======================
            for num_selected_sensors in range(1, num_sensors + 1):
                acc_all_combinations = []
                sensor_combinations = []
                confusion_matrices = []

                for sensor in sensors:
                    if sensor not in best_sensors:
                        current_combination = best_sensors + [sensor]
                        selected_channels = []

                        for s in current_combination:
                            selected_channels.extend([2 * s, 2 * s + 1])

                        X = np.array([
                            extract_features(
                                np.atleast_2d(
                                    trial[selected_channels, onset:]
                                ),
                                'covar'
                            )
                            for trial in np.array(trials, dtype=float)
                        ])
                        y = labels

                        clf = RidgeClassifier()
                        cv_scores = []
                        conf_mats = []

                        for train_idx, test_idx in cv.split(X, y):
                            X_train, X_test = X[train_idx], X[test_idx]
                            y_train, y_test = y[train_idx], y[test_idx]

                            scaler = StandardScaler()
                            X_train = scaler.fit_transform(X_train)
                            X_test = scaler.transform(X_test)

                            clf.fit(X_train, y_train)
                            preds = clf.predict(X_test)

                            cv_scores.append(accuracy_score(y_test, preds))
                            conf_mats.append(confusion_matrix(y_test, preds))

                        acc_all_combinations.append(np.mean(cv_scores))
                        sensor_combinations.append(current_combination)
                        confusion_matrices.append(np.mean(conf_mats, axis=0))

                best_idx = np.argmax(acc_all_combinations)
                best_sensors = sensor_combinations[best_idx]

                best_accuracy_per_sensor_count.append(acc_all_combinations[best_idx])
                best_sensor_combinations.append(best_sensors)
                best_confusion_matrices.append(confusion_matrices[best_idx])

                print(
                    f"      Sensors: {num_selected_sensors:02d} | "
                    f"Best: {best_sensors} | "
                    f"Acc: {acc_all_combinations[best_idx]:.4f}"
                )

            # =======================
            # Store results
            # =======================
            performance_metrics[subject][tuple(band)][onset] = {
                "acc": best_accuracy_per_sensor_count,
                "combo": best_sensor_combinations,
                "conf_matrix": best_confusion_matrices
            }
            
# %% Print Best trend         
num_sensors = 20
bands = list(performance_metrics[0].keys())  # e.g. [(1,50), (1,100), ...]

band_trends = {band: np.zeros(num_sensors) for band in bands}

# -------------------------
# Compute trends
# -------------------------
for band in bands:
    subject_trends = []

    for subject in performance_metrics:
        # Collect all onset curves for this subject & band
        onset_accs = []

        for onset in performance_metrics[subject][band]:
            onset_accs.append(
                performance_metrics[subject][band][onset]["acc"]
            )

        onset_accs = np.array(onset_accs)  # shape: [n_onsets, num_sensors]

        # Best onset PER SENSOR COUNT
        best_per_sensor = np.max(onset_accs, axis=0)

        subject_trends.append(best_per_sensor)

    # Average across subjects
    band_trends[band] = np.mean(subject_trends, axis=0)
    

num_sensors = 20
best_acc_trend = np.zeros(num_sensors)

for subject in performance_metrics:
    acc_trend_subject = np.zeros(num_sensors)

    for band in performance_metrics[subject]:
        for onset in performance_metrics[subject][band]:
            acc_list = performance_metrics[subject][band][onset]["acc"]
            acc_trend_subject = np.maximum(acc_trend_subject, acc_list)

    best_acc_trend += acc_trend_subject

# Average across subjects
best_acc_trend /= len(performance_metrics)
print(best_acc_trend)
