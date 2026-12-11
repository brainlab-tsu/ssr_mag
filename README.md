# ssr_mag

Analysis code for magnetometer-based silent-speech recognition (SSR), including
OPM headphone and neckband recordings, ambient Aichi neckband recordings, and a
matched commercial ExG-headphone benchmark.

## Study overview

The repository supports the following analyses:

| Experiment | Sensor/form factor | Environment | Task | Participants | Role in the study |
|---|---|---|---|---:|---|
| Primary silent-command experiment | OPM headphone | Magnetically shielded room | 12 commands | 9 | Primary proof-of-concept |
| Matched contact-sensor benchmark | Commercial ExG headphone | Same task protocol | 12 commands | 9 | Controlled sensing benchmark |
| Similar-word experiment | OPM headphone | Magnetically shielded room | 11 phonologically similar words | 6 | Task-transfer feasibility |
| Neckband experiment | OPM neckband | Magnetically shielded room | 11 phonologically similar words | 2 | Form-factor feasibility |
| Ambient experiment | Aichi neckband | Unshielded/ambient | 11 phonologically similar words | 2 | Exploratory ambient feasibility |

The primary OPM and matched ExG analyses use the following 12 commands:

`Call Mom`, `Clear Notification`, `Clear Calendar`, `Close Camera`,
`Decrease Volume`, `Increase Volume`, `Join Meeting`, `Leave Call`,
`Lock Screen`, `Mute Microphone`, `Open Camera`, and `Play Music`.

The similar-word experiments use:

`aba`, `ada`, `aga`, `aka`, `doe`, `goat`, `had`, `heed`, `hood`, `kale`,
and `tail`.

## Analysis hierarchy

For the matched ExG benchmark, the primary analysis is fixed in advance to
match the computational definition of the primary OPM analysis:

- 1–50 Hz signal band;
- 1.5-s silent-command epochs;
- covariance features;
- fold-specific standardization;
- RidgeClassifier;
- eight-fold shuffled StratifiedKFold with random state 42; and
- accuracy as the primary metric.

The additional feature and classifier search is a secondary sensitivity
analysis. Per-participant best-feature or best-classifier values are descriptive
post hoc results and must not replace the fixed covariance–Ridge benchmark.
Nested cross-validation would be required to report an optimized model as an
unbiased held-out estimate.

## Repository structure

```text
ssr_mag/
├── README.md
├── requirements.txt
├── dsp_module.py
├── feature_extraction.py
├── get_data.py
├── silent_user_dependent_all_clf.py
├── silent_user_dependent_clf_optimization_Ridge.py
├── silent_user_dependent_sensor_selection.py
├── silent_user_independent_all_clf.py
├── silent_user_independent_cross_subject_CL.py
├── silent_user_independent_cross_subject_CL_2.py
├── plot_mxg_results.py
├── main.py
├── exg_data_loader.py
├── exg_preprocessing.py
├── exg_epoching.py
├── exg_feature_extraction.py
├── exg_decoding.py
├── exg_evaluation.py
├── plot_exg_results.py
├── test_opm_matched_exg.py
├── OPM_data/                    # local raw OPM data; not committed
├── data/                        # local raw ExG data; not committed
└── derivatives/                 # cached datasets and analysis outputs
    └── exg_results/
```

### OPM/MxG code

| File | Purpose |
|---|---|
| `dsp_module.py` | Filtering and signal-processing utilities used by the OPM analyses. |
| `get_data.py` | Loads OPM recordings and metadata, preprocesses continuous data, creates epochs, and balances trials. |
| `feature_extraction.py` | Extracts covariance and other fixed-length features from OPM trials. |
| `silent_user_dependent_all_clf.py` | Within-participant comparison of compatible scikit-learn classifiers. |
| `silent_user_dependent_clf_optimization_Ridge.py` | Hyperparameter optimization for the user-dependent RidgeClassifier analysis. |
| `silent_user_dependent_sensor_selection.py` | Forward sensor-selection and sensor-count analyses. |
| `silent_user_independent_all_clf.py` | Cross-participant comparison of conventional classifiers. |
| `silent_user_independent_cross_subject_CL.py` | LOSO deep-learning analysis with participant-specific calibration and curriculum learning. |
| `silent_user_independent_cross_subject_CL_2.py` | Extended cross-subject implementation used for model variants/ablation analyses. |
| `plot_mxg_results.py` | Reproduces OPM/MxG result panels from cached derivative files. |

### Matched ExG-headphone code

| File | Purpose |
|---|---|
| `main.py` | Batch entry point for the matched ExG-headphone analysis. |
| `exg_data_loader.py` | Loads the 16-channel LabRecorder XDF stream and event markers. |
| `exg_preprocessing.py` | Applies ExG filtering, optional referencing, and resampling. |
| `exg_epoching.py` | Creates silent-command epochs from event timestamps. |
| `exg_feature_extraction.py` | Implements the 16 ExG feature families, including covariance and log-covariance. |
| `exg_decoding.py` | Defines the fixed classifier set and shared cross-validation folds. |
| `exg_evaluation.py` | Runs the primary matched model and secondary feature/classifier sensitivity analyses. |
| `plot_exg_results.py` | Produces ExG heatmaps, comparison plots, confusion matrices, and source-data tables. |
| `test_opm_matched_exg.py` | Unit tests for command mapping, features, classifier construction, and cross-validation. |

## Environment setup

Python 3.11 is recommended. Create a clean environment from Anaconda Prompt or
a terminal:

```bash
conda create -n ssr_mag python=3.11 -y
conda activate ssr_mag
python -m pip install --upgrade pip
python -m pip install numpy scipy pandas matplotlib seaborn scikit-learn==1.8.0 joblib threadpoolctl tqdm pyxdf
```

The conventional OPM and matched ExG pipelines do not require PyTorch. Install
PyTorch only for the cross-subject neural-network and curriculum-learning
analyses. Select the build appropriate for the local CPU/GPU and CUDA driver
from the official PyTorch installation guide. A typical installation is:

```bash
python -m pip install torch
```

Verify the environment:

```bash
python -c "import numpy, scipy, sklearn; print(numpy.__version__, scipy.__version__, sklearn.__version__)"
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

The second command is needed only when running the deep-learning analyses.
PyTorch is intentionally not imported by the matched ExG linear-classifier
pipeline.

## Raw-data layout

Raw participant recordings are not stored in Git. Obtain the de-identified data
according to the manuscript's Data Availability statement and place them in the
following local directories.

### OPM recordings

The legacy OPM scripts expect one directory per participant under `OPM_data/`:

```text
OPM_data/
├── user1/
├── user2/
├── ...
└── user9/
```

Each participant directory must contain the recording and corresponding
metadata files expected by `get_data.py`. If a different root is used, update
`PARENT_DIR` in the relevant OPM analysis script.

### ExG-headphone recordings

The matched ExG pipeline recursively discovers XDF recordings and pairs them
with their metadata JSON files:

```text
data/commands/
├── Metadata/
│   └── P001/
│       └── S001/
│           └── *_SSR_metadata.json
└── sub-P001/
    └── ses-S001/
        └── headphone/
            └── sub-P001_ses-S001_task-silent_run-001_headphone.xdf
```

The default ExG analysis retains the native sampling rate, analyzes the 1–50 Hz
band, excludes fixation from the class labels, and evaluates only silent-command
markers.

## Derivative data files

The `derivatives/` directory contains cached intermediate datasets and compact
result files used to reproduce the manuscript and supplementary figures. These
are not interchangeable with raw recordings.

### User-dependent and user-independent OPM results

| File | Contents/use |
|---|---|
| `acc_clf_final.npz` | Participant-by-classifier accuracy matrix for the user-dependent OPM analysis. |
| `acc_clf_cross_subject_final.npz` | Cross-participant classifier accuracies. |
| `performance_metrics_user_dependent_final.npz` | Detailed user-dependent metrics and confusion matrices. |
| `acc_loc.npz` | Regional sensor-location comparison, including face- and peri-auricular configurations. |
| `acc_trial_final.npz` | Accuracy as a function of the amount of participant-specific training/calibration data. |

### Frequency and sensor analyses

| File | Contents/use |
|---|---|
| `performance_metrics_SS_50Hz.npz` | User-dependent results for the 1–50 Hz band. |
| `performance_metrics_SS_50-100.npz` | User-dependent results for the isolated 50–100 Hz band. |
| `performance_metrics_SS_100-200.npz` | User-dependent results for the isolated 100–200 Hz band. |
| `performance_metrics_SS_200-300.npz` | User-dependent results for the isolated 200–300 Hz band. |
| `performance_metrics_SS_300Hz.npz` | User-dependent broadband results for 1–300 Hz. |
| `user_independent_frequency_data.npz` | Cross-participant performance across frequency ranges. |
| `performance_metrics_sensor_selection_final.npz` | Forward-selection accuracies, selected sensor combinations, and associated metrics. |

### Cross-subject calibration and curriculum learning

| File | Contents/use |
|---|---|
| `cross_subject_data50.pkl` | Large cached 1–50 Hz trial-level dataset containing per-participant trials and labels for LOSO training. The deep-learning script downsamples the 2,000-Hz data to 200 Hz. |
| `cross_subject_data50.zip` | Compressed distribution copy of `cross_subject_data50.pkl`; extract before analysis. |
| `calibration_learning_curves_CL.npz` | Cached learning curves across participant-specific calibration conditions. |
| `user_independent_multiple_CL.npz` | Aggregated cross-subject/calibration results used for curriculum-learning comparison plots. |

### Similar-word and neckband feasibility results

| File | Contents/use |
|---|---|
| `silent_user_dependent_all_clf_headphone_words.npz` | OPM-headphone user-dependent results for the 11-word task (N=6). |
| `silent_user_dependent_all_clf_neckband_words.npz` | OPM-neckband user-dependent results for the same 11-word task (N=2). |
| `all_performance_silent_necklace.pkl` | Silent Aichi-neckband classification results used for the exploratory ambient analysis (N=2). |

### Feature and visualization caches

| File | Contents/use |
|---|---|
| `all_subjects_features_labels.npz` | Large all-participant feature and label cache used for embedding and group-level visualizations. |
| `all_subjects_features_labels.zip` | Compressed distribution copy of the all-participant feature cache. |
| `tsne_user0_features_labels.npz` | Features and labels used for the participant-level t-SNE visualization. |

### Matched ExG results

`derivatives/exg_results/` stores the outputs of the matched ExG pipeline:

| Output | Contents/use |
|---|---|
| `*_band-1-50Hz_silent_exg_opm_matched_results.pkl` | Full per-recording metrics, confusion matrices, primary matched result, and sensitivity results. |
| `*_summary.json` | Compact human-readable summary for the corresponding recording. |
| `exg_opm_matched_group_summary.json` | Group-level summary of the fixed matched analysis and secondary sensitivity analyses. |
| `exg_opm_matched_participant_results.csv` | Participant-level primary and sensitivity results. |
| `exg_opm_matched_confusion_matrices.npz` | Group confusion-matrix source data. |
| `figures/` | ExG plots and the CSV source tables generated by `plot_exg_results.py`. |

Inspect the keys of an NPZ file without loading object arrays:

```bash
python -c "import numpy as np; f=np.load('derivatives/acc_clf_final.npz'); print(f.files)"
```

Some legacy NPZ files contain saved Python dictionaries. Load only trusted
files and use `allow_pickle=True` when required:

```python
import numpy as np

data = np.load(
    "derivatives/performance_metrics_user_dependent_final.npz",
    allow_pickle=True,
)
print(data.files)
```

Likewise, load PKL files only when they were produced by this project or came
from a trusted archive.

## Running the analyses

Run all commands from the repository root so relative data paths resolve
consistently.

### User-dependent OPM analysis

```bash
python silent_user_dependent_all_clf.py
python silent_user_dependent_clf_optimization_Ridge.py
python silent_user_dependent_sensor_selection.py
```

The configuration blocks near the top of these scripts define the data root,
frequency band, cross-validation folds, and parallel worker count. The primary
12-command analysis uses eight-fold shuffled stratified cross-validation with
random state 42.

### Cross-subject OPM analysis

Place `cross_subject_data50.pkl` in `derivatives/` and update the input constant
in the selected script if it still points to the legacy `data_details/` folder:

```bash
python silent_user_independent_cross_subject_CL.py
```

The zero-calibration condition excludes all data from the held-out participant
from training, validation, and model selection. For calibrated conditions,
calibration trials must be removed from the final test set and used only for
adaptation.

### Matched ExG-headphone analysis

Run the fixed matched model and the secondary sensitivity analysis:

```bash
python main.py \
  --data-dir data/commands \
  --metadata-dir data/commands/Metadata \
  --results-dir derivatives/exg_results
```

On Windows Command Prompt, enter the command on one line. In Spyder, edit the
configuration block near the top of `main.py`, set the working directory to the
repository root, and run the complete file.

Run the ExG tests:

```bash
python -m unittest test_opm_matched_exg.py
```

Generate ExG comparison figures and source-data tables:

```bash
python plot_exg_results.py \
  --results-dir derivatives/exg_results \
  --pattern "*_band-1-50Hz_silent_exg_opm_matched_results.pkl" \
  --metric accuracy \
  --no-show
```

The paper's matched ExG benchmark must be computed from the saved
`primary_matched` covariance–Ridge result. Figures based on a separately chosen
`best_overall` model for each participant are exploratory sensitivity analyses.

## Large-file and GitHub policy

Do not commit raw participant recordings or multi-gigabyte cached datasets to
GitHub. In particular, the following files exceed normal GitHub limits and
should be distributed through the data archive specified in the manuscript:

- `all_subjects_features_labels.npz` and its ZIP archive;
- `cross_subject_data50.pkl` and its ZIP archive;
- raw `.xdf` recordings;
- raw or epoched participant `.npz` recordings; and
- trained `.pth` model checkpoints.

Recommended `.gitignore` entries:

```gitignore
OPM_data/
data/
derivatives/all_subjects_features_labels.npz
derivatives/all_subjects_features_labels.zip
derivatives/cross_subject_data50.pkl
derivatives/cross_subject_data50.zip
results/
*.pth
__pycache__/
*.py[cod]
.spyproject/
```

Compact figure-source files may be committed only if permitted by the study's
data-sharing and de-identification requirements.

## Reproducibility notes

- Keep command labels and their order fixed across participants before summing
  confusion matrices.
- Fit all scalers and feature-selection steps using training folds only.
- Use the same cross-validation splits for every feature–classifier comparison.
- Treat each participant, rather than each XDF file, as the group-level unit. If
  a participant has multiple recordings, aggregate within participant first.
- Report pooled confusion matrices as pooled trial-level results; do not call
  them participant-averaged matrices unless participant-normalized matrices were
  averaged.
- Preserve the distinction between within-session user-dependent performance,
  zero-calibration cross-participant performance, and calibrated adaptation.
- The current data do not evaluate stability across days or after device removal
  and remounting.

## Data availability

Raw recordings and large de-identified derivatives are not included in this Git
repository. Access and reuse should follow the Data Availability statement,
participant consent, and institutional approvals reported in the manuscript.
Compact derived results and figure-source tables can be released separately to
support verification of the reported analyses.

## License

The analysis code is licensed under the MIT License.