import os
import numpy as np

from typing import Tuple
import warnings
from dsp_module import DSP 


def load_metadata(dir_path:str) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    wav_names = {os.path.splitext(f)[0] for f in os.listdir(dir_path) if f.endswith('.wav')}

    npz_file = [f for f in os.listdir(dir_path) if f.endswith('.npz') and f != 'ts.npz' and f != 'mic_ts.npz' and 'metadata' in f and os.path.splitext(f)[0] not in wav_names]
    npz_file = npz_file[0]
  
    file_path = os.path.join(dir_path, npz_file)
    raw = np.load(file_path)
        
    conditions = raw['conditions']
    duration = raw['duration']
    trial_duration = raw['times'][0]
    names = raw['names']
    
    return conditions, duration, trial_duration, names

def load_data(dir_path:str) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    
    npz_files = [f for f in os.listdir(dir_path) if f.endswith('.npz') and f != 'ts.npz' and 'metadata' not in f]

    data = None
    fs = None
    start = None

    for npz_file in npz_files:
        
        file_path = os.path.join(dir_path, npz_file)
        raw = np.load(file_path)
        
        # Concatenate data
        if data is None:
            data = raw['data']
        else:
            data = np.concatenate((data, raw['data']), axis=1)
        
        if fs is None:
            fs = np.array([raw['fs']])
        else:
            fs = np.concatenate((fs, np.array([raw['fs']])))
            
        if start is None:
            start = np.array([raw['start']])
        else:
            start = np.concatenate((start, np.array([raw['start']])))
               
        raw.close()
        
    ts_file_path = os.path.join(dir_path, 'ts.npz')
    ts_raw = np.load(ts_file_path)
    ts = ts_raw['ts']
    label = ts_raw['label']
    ts_raw.close()
    
    if np.all(fs == fs[0]):
        fs = fs[0]
    else:
        warnings.warn("Different fs. Downsampling may be necessary.")
    
    return data, fs, start, ts, label

def do_preprocessing(data, fs, cutoff, type = 'bandpass'):
    fc = fs/2
    dsp = DSP(fs)
    notch_filtered_data = dsp.notch_out_60Hz_harmonics(data, fc, notch_width=3)
    if type == 'lowpass':
        cutoff = cutoff
        filtered_data =  dsp.butter_lowpass_filter(notch_filtered_data, cutoff)
        return filtered_data
    else:
        lowcut = cutoff[0]
        highcut = cutoff[1]
        bandpass_notch_filtered_data =  dsp.butter_bandpass_filter(notch_filtered_data, [lowcut, highcut])

    return bandpass_notch_filtered_data

# Gradiometry
def gradiometry(data):
    grad = [[]]*8
    for i in range(8):
        inds = [i*2, i*2+1]
        [U,S,V] = np.linalg.svd(data[inds].T, full_matrices=False)
        reconst = np.dot(U[:,1:]* S[1:], V[1:,:])
        grad[i] = reconst[:,0]-reconst[:,1]
    return np.array(grad)
    

def epoch_data(data, fs, labels,  time_stamps, trial_length):
  
    trial_length = int(trial_length * fs)  

    trials = []
    trial_labels = []

    for ts, label in zip(time_stamps, labels):
        start_index = int(ts * fs)
        end_index = start_index + trial_length

        if end_index <= data.shape[1]:
            trial = data[:, start_index:end_index]
            trials.append(trial)
            trial_labels.append(label)

    trials = np.stack(trials, axis=0)
    trial_labels = np.array(trial_labels)

    return trials, trial_labels

# def get_balanced_trials(trials, labels):

#     unique_labels, label_counts = np.unique(labels, return_counts=True)
#     min_epochs = np.min(label_counts)

#     indices_per_label = []

#     for label in unique_labels:
#         label_indices = np.where(labels == label)[0]
#         np.random.shuffle(label_indices)
#         indices_per_label.append(label_indices[:min_epochs])

#     indices_to_keep = np.concatenate(indices_per_label)
    
#     balanced_trials = trials[indices_to_keep]
#     balanced_labels = labels[indices_to_keep]
    
#     return balanced_trials, balanced_labels

def get_balanced_trials(trials, labels):
    # Convert trials and labels to numpy arrays if they aren't already
    trials = np.array(trials, dtype=object)
    labels = np.array(labels)

    # Identify the unique labels and count occurrences
    unique_labels, label_counts = np.unique(labels, return_counts=True)
    min_epochs = np.min(label_counts)  # Minimum number of samples across labels

    indices_per_label = []
    
    for label in unique_labels:
        # Get indices for each label
        label_indices = np.where(labels == label)[0]
        np.random.shuffle(label_indices)  # Shuffle indices randomly for each label
        indices_per_label.append(label_indices[:min_epochs])  # Keep only min_epochs per label
    
    # Concatenate indices for balanced data selection
    indices_to_keep = np.concatenate(indices_per_label)
    np.random.shuffle(indices_to_keep)  # Shuffle overall indices to mix classes

    # Select balanced trials and labels
    balanced_trials = np.array([trials[i] for i in indices_to_keep], dtype=object)
    balanced_labels = labels[indices_to_keep]
    
    return balanced_trials, balanced_labels
