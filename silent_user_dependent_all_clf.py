# -*- coding: utf-8 -*-
"""
Words Classification Headphone: Single subject Offline
"""
import os

import numpy as np
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.utils import all_estimators
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.base import ClassifierMixin

import warnings

from get_data import load_metadata, load_data, do_preprocessing, epoch_data, get_balanced_trials
from feature_extraction import extract_features

# function to compute confusion matrix
def cm(y_true, y_pred):
    return confusion_matrix(y_true, y_pred)

warnings.filterwarnings("ignore")  

# Load data
PARENT_DIR = "OPM_data_commands"
dir_paths = [os.path.join(PARENT_DIR, sub_dir) for sub_dir in os.listdir(PARENT_DIR) if os.path.isdir(os.path.join(PARENT_DIR, sub_dir))]

# constants
C = 0.0027
FS = 2000
CUTOFF = [1,50]
FEAT_TYPE = ['covar']

all_classifiers = {}
excluded_classifiers = {
    "CategoricalNB", "ComplementNB", "MultinomialNB", 
    "DummyClassifier", "LabelPropagation", "LabelSpreading",
    "RadiusNeighborsClassifier","QuadraticDiscriminantAnalysis",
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


acc_clf = np.zeros([len(dir_paths), len(all_classifiers)])
performance_metrics = {}
cv = StratifiedKFold(n_splits=8, shuffle=True, random_state=42)

trials_all, labels_all = [], []

for subject, dir_path in enumerate(dir_paths):
    folder_name = os.path.basename(dir_path)
    subject_name = folder_name
    print(f"\nProcessing Subject: {subject_name}")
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
        
    # selected_sensors = list(np.arange(14,32,1))
    X = np.array([extract_features(trial, FEAT_TYPE[0]) for trial in np.array(trials,dtype = float)])
    y = labels
                    
    for decoder, (clf_name, clf) in enumerate(all_classifiers.items()):
                        
        cv_scores = []
        confmat = []
        models_names = []
                            
        for train_idx, test_idx in cv.split(X, y):
                                
            X_train, X_test = X[train_idx], X[test_idx]
            scaler = StandardScaler()
            X_train = scaler.fit_transform(X_train)
                                
            X_test = scaler.transform(X_test)
                                    
            y_train, y_test = y[train_idx], y[test_idx]
                            
            clf.fit(X_train, y_train)
                                
            prediction = clf.predict(X_test)
                                
            accuracy = accuracy_score(y_test, prediction)
                                                
            cv_scores.append(accuracy)
                                    
            confmat.append(confusion_matrix(y_test, prediction))
                                                    
        mean_cv_score = np.mean(cv_scores, axis = 0)
        std_cv_score = np.std(cv_scores, axis = 0)
                                
        sum_cm = np.sum(confmat, axis=0)
                            
        performance_metrics[subject, clf_name] = {'clf_name': clf_name, 'acc': mean_cv_score, 'acc_std': std_cv_score, 'confmat': sum_cm}
                            
        acc_clf[subject, decoder]= mean_cv_score
        
    print(f"\nSubject {subject}: {np.max(acc_clf[subject,:])}")

                    
                        
    
                        
                        
