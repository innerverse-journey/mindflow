"""
Artifact detection and rejection module
"""

import numpy as np
from typing import List, Tuple, Dict
from sklearn.ensemble import IsolationForest
from scipy import stats
import pywt

class ArtifactDetector:
    """Detects and removes artifacts from EEG data using multiple methods"""
    
    def __init__(self, sampling_rate: int = 256):
        self.sampling_rate = sampling_rate
        self.isolation_forest = IsolationForest(contamination=0.1, random_state=42)
        
    def detect_artifacts(self, data: np.ndarray, 
                        methods: List[str] = ['amplitude', 'statistical', 'wavelet']) -> np.ndarray:
        """
        Detect artifacts using multiple methods
        
        Args:
            data: EEG data (channels x samples)
            methods: List of methods to use for artifact detection
            
        Returns:
            Boolean mask where True indicates artifact
        """
        masks = []
        
        if 'amplitude' in methods:
            masks.append(self._detect_amplitude_artifacts(data))
        if 'statistical' in methods:
            masks.append(self._detect_statistical_artifacts(data))
        if 'wavelet' in methods:
            masks.append(self._detect_wavelet_artifacts(data))
            
        # Combine all masks (if any method detects artifact, mark as artifact)
        if masks:
            return np.any(masks, axis=0)
        return np.zeros(data.shape[1], dtype=bool)
    
    def _detect_amplitude_artifacts(self, data: np.ndarray) -> np.ndarray:
        """Detect artifacts based on amplitude thresholds"""
        # Use median absolute deviation for robust threshold
        mad = stats.median_abs_deviation(data, axis=1)
        threshold = 5.0  # Number of MAD for threshold
        
        mask = np.zeros(data.shape[1], dtype=bool)
        for ch_data, ch_mad in zip(data, mad):
            mask |= np.abs(ch_data) > (np.median(ch_data) + threshold * ch_mad)
            
        return mask
    
    def _detect_statistical_artifacts(self, data: np.ndarray) -> np.ndarray:
        """Detect artifacts using isolation forest"""
        # Prepare features for artifact detection
        features = []
        for ch_data in data:
            # Calculate rolling statistics
            window = int(0.1 * self.sampling_rate)  # 100ms window
            rolling_std = np.array([np.std(ch_data[i:i+window]) 
                                  for i in range(len(ch_data)-window)])
            rolling_mean = np.array([np.mean(ch_data[i:i+window]) 
                                   for i in range(len(ch_data)-window)])
            
            features.extend([rolling_std, rolling_mean])
            
        features = np.vstack(features).T
        
        # Fit and predict
        self.isolation_forest.fit(features)
        predictions = self.isolation_forest.predict(features)
        
        # Convert predictions to mask (-1 indicates outlier in isolation forest)
        mask = predictions == -1
        
        # Pad mask to match original data length
        pad_width = data.shape[1] - len(mask)
        if pad_width > 0:
            mask = np.pad(mask, (0, pad_width), mode='edge')
            
        return mask
    
    def _detect_wavelet_artifacts(self, data: np.ndarray) -> np.ndarray:
        """Detect artifacts using wavelet transform"""
        mask = np.zeros(data.shape[1], dtype=bool)
        
        for ch_data in data:
            # Perform wavelet decomposition
            coeffs = pywt.wavedec(ch_data, 'db4', level=4)
            
            # Calculate threshold for each level
            thresholds = []
            for coef in coeffs:
                mad = stats.median_abs_deviation(coef)
                threshold = mad * np.sqrt(2 * np.log(len(coef)))
                thresholds.append(threshold)
            
            # Reconstruct signal with zeroed coefficients above threshold
            clean_coeffs = []
            for coef, threshold in zip(coeffs, thresholds):
                clean_coef = pywt.threshold(coef, threshold, mode='hard')
                clean_coeffs.append(clean_coef)
                
            clean_signal = pywt.waverec(clean_coeffs, 'db4')
            
            # Identify artifacts as significant deviations between original and clean
            diff = np.abs(ch_data - clean_signal[:len(ch_data)])
            mask |= diff > np.std(diff) * 3
            
        return mask
    
    def remove_artifacts(self, data: np.ndarray, 
                        mask: np.ndarray, 
                        method: str = 'interpolate') -> np.ndarray:
        """
        Remove detected artifacts from the data
        
        Args:
            data: EEG data (channels x samples)
            mask: Boolean mask where True indicates artifact
            method: Method to use for artifact removal ('interpolate' or 'zero')
            
        Returns:
            Clean EEG data
        """
        clean_data = data.copy()
        
        if method == 'interpolate':
            for i in range(data.shape[0]):
                clean_data[i, mask] = np.interp(
                    np.flatnonzero(mask),
                    np.flatnonzero(~mask),
                    data[i, ~mask]
                )
        elif method == 'zero':
            clean_data[:, mask] = 0
            
        return clean_data
