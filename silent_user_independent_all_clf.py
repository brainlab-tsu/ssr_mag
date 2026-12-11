# -*- coding: utf-8 -*-
"""
12 Commands Classification Headphone Cross subject
"""
import os
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score
from sklearn.base import ClassifierMixin
from sklearn.utils import all_estimators
from get_data import load_metadata, load_data, do_preprocessing, epoch_data, get_balanced_trials
from feature_extraction import extract_features
import pickle
import warnings
warnings.filterwarnings("ignore")
# Load data
PARENT_DIR = "OPM_data"
dir_paths = [os.path.join(PARENT_DIR, sub_dir) for sub_dir in os.listdir(PARENT_DIR) if os.path.isdir(os.path.join(PARENT_DIR, sub_dir))]

# constants
C = 0.0027
FS = 2000
CUTOFF = [1,300] # change frequencu cutoff to test other freq. ranges

FEAT_TYPE = ['covar'] # include more features ('mpf' or 'rms') etc. to test 


trials_all, labels_all = [], []

for dir_path in dir_paths:
    conditions, duration, trial_duration, names = load_metadata(dir_path)
    data, fs, start, ts, label = load_data(dir_path)
    data = data/C
    TS = ts - start[0]
    data_filt = do_preprocessing(data, FS, CUTOFF, 'bandpass')
    trials, labels = epoch_data(data_filt, fs, label, TS, 1.5)
    trials, labels = get_balanced_trials(trials, labels)
    ind = np.where(labels=='+')[0]
    trials = trials[np.where(labels!='+')[0]]
    labels = labels[np.where(labels!='+')[0]]
    trials_all.append(trials)
    labels_all.append(labels)

# with open("cross_subject_data300.pkl", "rb") as f:
#     data = pickle.load(f)
#     trials_all = data["trials_all"]
#     labels_all = data["labels_all"]
        
trials_all = np.array(trials_all, dtype=object)  
labels_all = np.array(labels_all, dtype=object)  

all_classifiers = {}
excluded_classifiers = {
    "CategoricalNB", "ComplementNB", "MultinomialNB", 
    "DummyClassifier", "LabelPropagation", "LabelSpreading",
    "RadiusNeighborsClassifier",
}

for name, clf in all_estimators(type_filter="classifier"):
    if name in excluded_classifiers:
        continue  
    try:
        instance = clf()
        if hasattr(instance, "max_iter"):
            instance.set_params(max_iter=2000) # can increase iterations
            
        if isinstance(instance, ClassifierMixin) and "base_estimator" not in clf().get_params():
            all_classifiers[name] = instance
    except Exception:
        pass 

acc = np.zeros([len(dir_paths), len(all_classifiers)])
for i, (test_trials, test_labels) in enumerate(zip(trials_all, labels_all)):
    train_trials = [trial for j, trials in enumerate(trials_all) if j != i for trial in trials]
    train_labels = [label for j, labels in enumerate(labels_all) if j != i for label in labels]
    
    for feat, feature_name in enumerate(FEAT_TYPE):

        for decoder, (clf_name, clf) in enumerate(all_classifiers.items()):

            X_train = np.array([extract_features(trial, feature_name) for trial in np.array(train_trials, dtype = float)])
            scaler = StandardScaler()
            
            X_train = scaler.fit_transform(X_train)
            y_train = np.array(train_labels)
            clf.fit(X_train, y_train)

            X_test = np.array([extract_features(trial, feature_name) for trial in np.array(test_trials,dtype = float)])
            X_test = scaler.transform(X_test)
            y_test = np.array(test_labels)
            prediction = clf.predict(X_test)
            accuracy = accuracy_score(y_test, prediction)
            acc[i,decoder] = accuracy # change to acc[i,feat,decoder] if testing more features
    print(i)

