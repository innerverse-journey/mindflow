"""
Preprocessing utilities for EEG signal processing.
"""

import numpy as np
from scipy import signal
from typing import Tuple, List, Dict
import mne
from dataclasses import dataclass

@dataclass
class PreprocessingParams:
    """Parameters for EEG preprocessing."""
    sampling_rate: int = 256
    notch_freq: float = 60.0  # Hz
    bandpass_low: float = 0.5  # Hz
    bandpass_high: float = 100.0  # Hz
    window_size: float = 4.0  # seconds
    overlap: float = 0.5  # 50% overlap
    artifact_threshold: float = 100.0  # μV
    
class EEGPreprocessor:
    """Class for preprocessing EEG signals."""
    
    def __init__(self, params: PreprocessingParams = None):
        self.params = params or PreprocessingParams()
        self._setup_filters()
        
    def _setup_filters(self):
        """Initialize filters."""
        nyquist = self.params.sampling_rate / 2.0
        
        # Notch filter
        notch_b, notch_a = signal.iirnotch(
            self.params.notch_freq, 
            Q=30.0, 
            fs=self.params.sampling_rate
        )
        self.notch_filter = (notch_b, notch_a)
        
        # Bandpass filter
        self.bandpass_filter = signal.butter(
            N=4,
            Wn=[self.params.bandpass_low / nyquist, 
                self.params.bandpass_high / nyquist],
            btype='band'
        )
        
    def remove_artifacts(self, data: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Remove artifacts using amplitude thresholding and interpolation.
        
        Args:
            data: EEG data of shape (n_channels, n_samples)
            
        Returns:
            Tuple of (cleaned_data, artifact_mask)
        """
        artifact_mask = np.abs(data) > self.params.artifact_threshold
        cleaned_data = data.copy()
        
        for ch in range(data.shape[0]):
            bad_indices = artifact_mask[ch]
            if np.any(bad_indices):
                # Create interpolation points
                good_indices = ~bad_indices
                x_good = np.where(good_indices)[0]
                x_bad = np.where(bad_indices)[0]
                
                # Interpolate bad points
                cleaned_data[ch, bad_indices] = np.interp(
                    x_bad, x_good, data[ch, good_indices]
                )
                
        return cleaned_data, artifact_mask
        
    def apply_filters(self, data: np.ndarray) -> np.ndarray:
        """
        Apply notch and bandpass filters to the data.
        
        Args:
            data: EEG data of shape (n_channels, n_samples)
            
        Returns:
            Filtered data
        """
        filtered_data = data.copy()
        
        # Apply notch filter
        notch_b, notch_a = self.notch_filter
        filtered_data = signal.filtfilt(notch_b, notch_a, filtered_data, axis=1)
        
        # Apply bandpass filter
        bp_b, bp_a = self.bandpass_filter
        filtered_data = signal.filtfilt(bp_b, bp_a, filtered_data, axis=1)
        
        return filtered_data
        
    def get_windows(self, data: np.ndarray) -> List[np.ndarray]:
        """
        Split data into overlapping windows.
        
        Args:
            data: EEG data of shape (n_channels, n_samples)
            
        Returns:
            List of windowed data arrays
        """
        window_samples = int(self.params.window_size * self.params.sampling_rate)
        overlap_samples = int(window_samples * self.params.overlap)
        
        windows = []
        start = 0
        while start + window_samples <= data.shape[1]:
            window = data[:, start:start + window_samples]
            windows.append(window)
            start += window_samples - overlap_samples
            
        return windows
        
    def preprocess(self, data: np.ndarray) -> Dict:
        """
        Apply full preprocessing pipeline to EEG data.
        
        Args:
            data: Raw EEG data of shape (n_channels, n_samples)
            
        Returns:
            Dictionary containing:
            - cleaned_data: Preprocessed continuous data
            - windows: List of preprocessed windows
            - artifact_mask: Boolean mask of detected artifacts
        """
        # Remove artifacts
        cleaned_data, artifact_mask = self.remove_artifacts(data)
        
        # Apply filters
        filtered_data = self.apply_filters(cleaned_data)
        
        # Get windows
        windows = self.get_windows(filtered_data)
        
        return {
            'cleaned_data': filtered_data,
            'windows': windows,
            'artifact_mask': artifact_mask
        }

class RealTimePreprocessor(EEGPreprocessor):
    """Extension of EEGPreprocessor for real-time processing."""
    
    def __init__(self, params: PreprocessingParams = None):
        super().__init__(params)
        self._init_buffers()
        
    def _init_buffers(self):
        """Initialize buffers for real-time processing."""
        self.buffer_size = int(self.params.window_size * self.params.sampling_rate)
        self.data_buffer = []
        self.artifact_buffer = []
        
    def update(self, new_data: np.ndarray) -> Dict:
        """
        Update buffers with new data and process.
        
        Args:
            new_data: New EEG data chunk of shape (n_channels, n_samples)
            
        Returns:
            Dictionary containing:
            - cleaned_data: Preprocessed data chunk
            - window: Latest complete window (if available)
            - artifact_mask: Boolean mask of detected artifacts
        """
        # Remove artifacts from new data
        cleaned_chunk, artifact_mask = self.remove_artifacts(new_data)
        
        # Apply filters to new data
        filtered_chunk = self.apply_filters(cleaned_chunk)
        
        # Update buffers
        self.data_buffer.append(filtered_chunk)
        self.artifact_buffer.append(artifact_mask)
        
        # Maintain buffer size
        total_samples = sum(chunk.shape[1] for chunk in self.data_buffer)
        while total_samples > self.buffer_size:
            removed_chunk = self.data_buffer.pop(0)
            self.artifact_buffer.pop(0)
            total_samples -= removed_chunk.shape[1]
        
        # Create window if enough data
        window = None
        if total_samples >= self.buffer_size:
            window = np.concatenate(self.data_buffer, axis=1)
            window = window[:, -self.buffer_size:]
        
        return {
            'cleaned_data': filtered_chunk,
            'window': window,
            'artifact_mask': artifact_mask
        }
