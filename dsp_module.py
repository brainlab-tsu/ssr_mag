"""
dsp_module for Digital Signal Processing
"""

from scipy import fft, signal
from scipy.signal import butter, iirnotch, iirpeak
import numpy as np
from typing import Tuple

## %%
'''
Basic digital signal processing
'''
class DSP:
    
    """
    DSP Class Methods:
        - _butter_bandpass: Design a Butterworth bandpass filter
        - butter_bandpass_filter: Apply a Butterworth bandpass filter.
        - _iir_notch: Apply an IIR notch filter.
        - notch_out_60Hz_harmonics: Remove harmonics of 60Hz.
        - notch_out_harmonics: Remove harmonics of a specified frequency.
        - butter_lowpass_filter: Apply a Butterworth lowpass filter.
        - butter_highpass_filter: Apply a Butterworth highpass filter.

    Usage:
        Instantiate the DSP class with a specified sampling frequency (fs) 
        and use its functions for data preprocessing.
    """
    
    def __init__(self, fs: float) -> None:
        """
        Initializes the DSP object.

        Parameters:
        - fs (float): Sampling frequency.
        """
        self.fs = fs

    
    def _butter_bandpass(self, lowcut: float, highcut: float, order: int = 5) -> np.ndarray:
     
        """
        Design a Butterworth bandpass filter.

        Parameters:
        - lowcut (float): Lower cutoff frequency.
        - highcut (float): Upper cutoff frequency.
        - order (int, optional): Filter order. Default is 5.

        Returns:
        - sos (ndarray): Second-order sections representation of the filter.
        """
        nyq = 0.5 * self.fs
        low = lowcut / nyq
        high = highcut / nyq
        sos = butter(order, [low, high], btype="band", output="sos")
        
        return sos

    
    def butter_bandpass_filter(self, data: np.ndarray, cutoff: list, order: int = 5) -> np.ndarray:
        """
        Apply Butterworth bandpass filter.

        Parameters:
        - data (ndarray): Input data
        - cutoff (list): List containing [lowcut, highcut] frequencies.
        - order (int, optional): Filter order. Default is 5.

        Returns:
        - filtered_data (ndarray): Filtered data.
        """
        
        # Validate inputs
        data = np.atleast_2d(data)
        
        if not (cutoff[0] <= 0.5 * self.fs and cutoff[1] < 0.5 * self.fs):
            raise ValueError("Cutoff frequencies must be less than Nyquist frequency.")
        if cutoff[1] <= cutoff[0]:
            raise ValueError("Highcut frequency must be greater than lowcut frequency.")
        
        # Apply Filter
        sos = self._butter_bandpass(cutoff[0], cutoff[1], order)
        filtered_data = signal.sosfiltfilt(sos, data)
        
        return filtered_data 


    def _iir_notch(self, data: np.ndarray, notch_freq: float, q_factor: float) -> np.ndarray:
        """
        Design an IIR notch filter.

        Parameters:
        - data (ndarray): Input data.
        - notch_freq (float): Frequency to notch out.
        - q_factor (float): Quality factor.

        Returns:
        - filtered_data (ndarray): Filtered data.
        """
        
        # Validate inputs
        data = np.atleast_2d(data)
        
        # Design and apply filter
        b_notch, a_notch = iirnotch(notch_freq, q_factor, self.fs)
        filtered_data = signal.filtfilt(b_notch, a_notch, data)
        
        return filtered_data


    def _iir_peak(self, data: np.ndarray, peak_freq: float, q_factor: float) -> np.ndarray:
        """
        Design an IIR peak filter.

        Parameters:
        - data (ndarray): Input data.
        - peak_freq (float): Frequency to peak.
        - q_factor (float): Quality factor.

        Returns:
        - filtered_data (ndarray): Filtered data.
        """
        # Validate inputs
        data = np.atleast_2d(data)
        
        if peak_freq > 0.5 * self.fs:
            raise ValueError("Peak frequency must be less than Nyquist frequency.")
        
        # Design and apply filter
        b_peak, a_peak = iirpeak(peak_freq, q_factor, self.fs)
        filtered_data = signal.filtfilt(b_peak, a_peak, data)
        
        return filtered_data
        

    def notch_out_60Hz_harmonics(self, data: np.ndarray, f_c: float, notch_width: float = 2) -> np.ndarray:
        """
        Apply notch filters to remove 60Hz harmonics from the data.

        Parameters:
        - data (ndarray): Input data.
        - f_c (float): Cutoff frequency for harmonics removal.
        - notch_width (float, optional): Width of the notch. Default is 2.

        Returns:
        - filtered_data (ndarray): Filtered data.
        """
        # Validate inputs
        
        data = np.atleast_2d(data)
            
        if not (f_c <= 0.5 * self.fs):
            raise ValueError("Cutoff frequency must be less than Nyquist frequency.")
            
        max_harmonic = int(f_c/60)

        if max_harmonic == 0:
            return data  # No harmonics to filter
        
        # Initialize filtered_data with the original data
        filtered_data = data.copy()

        for i in range(1, max_harmonic+1):
            filtered_data = self._iir_notch(filtered_data, 60.0 * i, 60 * i / notch_width)
        
        return filtered_data

    def notch_out_harmonics(self, data: np.ndarray, fl: float, f_c: float, notch_width: float = 2) -> np.ndarray:
        """
        Apply notch filters to remove harmonics from the data.

        Parameters:
        - data (ndarray): Input data.
        - fl (float): Base frequency of the harmonics.
        - f_c (float): Cutoff frequency for harmonics removal.
        - notch_width (float, optional): Width of the notch. Default is 2.

        Returns:
        - filtered_data (ndarray): Filtered data.
        """
        # Validate inputs
        
        data = np.atleast_2d(data)
            
        if not (f_c < 0.5 * self.fs):
            raise ValueError("Cutoff frequency must be less than Nyquist frequency.")
            
        if fl >= f_c:
            raise ValueError("'fl' must be less than 'f_c'.")

        filtered_data = data.copy()
        max_harmonic = int(f_c/fl)

        for i in range(1, max_harmonic+1):
            filtered_data = self._iir_notch(filtered_data, fl * i, fl * i / notch_width)

        return filtered_data


    def _butter_lowpass(self, cutoff: float, order: int = 5) -> np.ndarray:
        """
        Design a Butterworth lowpass filter.

        Parameters:
        - cutoff (float): Cutoff frequency.
        - order (int, optional): Filter order. Default is 5.

        Returns:
        - sos (ndarray): Filter coefficients.
        """
        nyq = 0.5 * self.fs
        normal_cutoff = cutoff / nyq
        sos = butter(order, normal_cutoff, btype='low', analog=False, output='sos')
        
        return sos


    def butter_lowpass_filter(self, data: np.ndarray, cutoff: float, order: int = 5) -> np.ndarray:
        """
        Apply Butterworth lowpass filter.

        Parameters:
        - data (ndarray): Input data.
        - cutoff (float): Cutoff frequency.
        - order (int, optional): Filter order. Default is 5.

        Returns:
        - filtered_data (ndarray): Filtered signal.
        """
        
        # Validate inputs
        
        data = np.atleast_2d(data)
            
        if cutoff > 0.5 * self.fs:
            raise ValueError("Cutoff frequency must be less than Nyquist frequency.")
        
        sos = self._butter_lowpass(cutoff, order=order)
        filtered_data = signal.sosfiltfilt(sos, data)
        
        return filtered_data


    def _butter_highpass(self, cutoff: float, order: int = 5) -> np.ndarray:
        """
        Design a Butterworth highpass filter.

        Parameters:
        - cutoff (float): Cutoff frequency.
        - order (int, optional): Filter order. Default is 5.

        Returns:
        - sos (ndarray): Filter coefficients.
        """
        nyq = 0.5 * self.fs
        normal_cutoff = cutoff / nyq
        sos = butter(order, normal_cutoff, btype='high', analog=False, output='sos')
        
        return sos


    def butter_highpass_filter(self, data: np.ndarray, cutoff: float, order: int = 5) -> np.ndarray:
        """
        Apply Butterworth highpass filter.

        Parameters:
        - data (ndarray): Input data.
        - cutoff (float): Cutoff frequency.
        - order (int, optional): Filter order. Default is 5.

        Returns:
        - filtered_data (ndarray): Filtered data.
        """
        # Validate inputs
        
        data = np.atleast_2d(data)
            
        sos = self._butter_highpass(cutoff, order=order)
        filtered_data = signal.sosfiltfilt(sos, data)
        
        return filtered_data

    
    def noise_density(self, data: np.ndarray, window_size: int, axis: int = None, detrend: bool = False) -> Tuple[np.ndarray, np.ndarray]:
        """
        Calculate the noise density of input data using n_samples DFFT window sizes.

        Parameters:
        - data (ndarray): Input data.
        - window_size (int): Window size in number of samples for Discrete Fourier Transform (DFFT) .
        - axis (int or None, optional): Axis to calculate on. Default is None, assuming the longer axis is the data.
        - detrend (bool, optional): Whether to detrend the data before calculating. Default is False.

        Returns:
        - f (ndarray): Frequency values of indices.
        - ffts (ndarray): Results in units/sqrt(Hz).
        """
        
        # Validate inputs
        data = np.atleast_2d(data)
        
        if axis is None:
            if data.shape[0] > data.shape[1]:
                data = data.T  # Transpose data if it's in the shape of n_samples x n_channels
        elif axis == 0:
            data = data.T
            
        if window_size > data.shape[1]:
            raise ValueError("window size exceeds the length of data.")
            
        n_channels = data.shape[0]
        runs = int(data.shape[1] / window_size)

        ffts = np.zeros((int(window_size/2+1), n_channels, runs))
        
        for run in range(runs):
            for channel in range(n_channels):
                temp = data[channel, int(window_size*run):int(window_size*(run+1))]
                temp = temp[0:int(window_size)]
                if detrend:
                    temp = signal.detrend(temp)
                else:
                    temp = temp - np.mean(temp)
                ffts[:, channel, run] = 2 / window_size * abs(fft.rfft(temp))
                
        ffts = np.mean(ffts, axis = 2) # Average ffts across runs 

        f = np.linspace(0, self.fs/2, int(window_size/2+1))

        return f, ffts


    def noise_spectrogram(self, data: np.ndarray, window_size: int, noverlap: int = 0, detrend=False)-> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Returns noise density spectrogram

        Args:
        - data (np.ndarray): Input data.
        - window_size (int): Window size in n_samples for DFFT.
        - noverlap (int, optional): Number of samples to overlap for each window, default is 0 overlap
        - detrend (bool, optional): Whether to detrend the data before calculating (default=`False`).

        Returns:
        - f (np.ndarray): Frequency of indices.
        - t (np.ndarray): Times of indices.
        - s (np.ndarray): 2D array of time x frequency, spectrogram results in units/rt(Hz).
        """
        
        # Validate inputs
        data = np.atleast_2d(data)
        
        if data.shape[0] > data.shape[1]:
            data = data.T  # Transpose data if it's in the shape of n_samples x n_channels
            
        if window_size > data.shape[1]:
            raise ValueError("window size exceeds the length of data.")       

        start = 0
        step = int(window_size - noverlap)
        t = []
        specgram = []
        while start + window_size < np.shape(data)[1]:
            f, ffts = self.noise_density(data[:, start:start+window_size], window_size, self.fs, detrend)
            t.append((start+window_size/2)/self.fs)
            specgram.append(np.squeeze(ffts))

            start += step

        t = np.array(t)
        s = np.array(specgram)

        return f, t, s
    
