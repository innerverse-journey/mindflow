"""
Complexity analysis module for EEG processing.
Implements various entropy and fractal dimension measures.
"""

import numpy as np
from scipy import stats
from antropy import sample_entropy, perm_entropy, spectral_entropy
from antropy import higuchi_fd, detrended_fluctuation
from dataclasses import dataclass
from typing import Dict, List, Tuple, Optional

@dataclass
class ComplexityParams:
    """Parameters for complexity analysis."""
    sampling_rate: int = 256
    entropy_m: int = 2  # embedding dimension for sample entropy
    entropy_r: float = 0.2  # tolerance for sample entropy
    perm_order: int = 3  # order for permutation entropy
    higuchi_kmax: int = 10  # kmax for Higuchi fractal dimension
    
class ComplexityAnalyzer:
    """Class for analyzing signal complexity measures."""
    
    def __init__(self, params: ComplexityParams = None):
        self.params = params or ComplexityParams()
        
    def compute_sample_entropy(self, data: np.ndarray) -> np.ndarray:
        """
        Compute Sample Entropy for each channel.
        
        Args:
            data: EEG data of shape (n_channels, n_samples)
            
        Returns:
            Array of sample entropy values
        """
        n_channels = data.shape[0]
        entropy_values = np.zeros(n_channels)
        
        for ch in range(n_channels):
            # Normalize the data to have unit variance
            signal = data[ch].copy()
            signal = (signal - np.mean(signal)) / np.std(signal)
            
            # Convert to integer sequence for sample entropy
            # Use smaller scaling to reduce entropy values
            signal = np.round(signal * 10).astype(int)
            
            entropy_values[ch] = sample_entropy(
                signal,
                order=self.params.entropy_m
            )
            
        return entropy_values
        
    def compute_multiscale_entropy(self, data: np.ndarray, 
                                 scales: int = 20) -> np.ndarray:
        """
        Compute Multiscale Sample Entropy.
        
        Args:
            data: EEG data of shape (n_channels, n_samples)
            scales: Number of temporal scales to compute
            
        Returns:
            Array of shape (n_channels, scales) containing entropy values
        """
        n_channels = data.shape[0]
        mse = np.zeros((n_channels, scales))
        
        for ch in range(n_channels):
            # Normalize the data to have unit variance
            signal = data[ch].copy()
            signal = (signal - np.mean(signal)) / np.std(signal)
            
            # Convert to integer sequence for sample entropy
            # Use smaller scaling to reduce entropy values
            signal = np.round(signal * 10).astype(int)
            
            for scale in range(1, scales + 1):
                # Coarse-grain the time series
                scaled_data = self._coarse_grain(signal, scale)
                
                # Compute sample entropy
                mse[ch, scale-1] = sample_entropy(
                    scaled_data,
                    order=self.params.entropy_m
                )
                
        return mse
        
    def compute_permutation_entropy(self, data: np.ndarray) -> np.ndarray:
        """
        Compute Permutation Entropy for each channel.
        
        Args:
            data: EEG data of shape (n_channels, n_samples)
            
        Returns:
            Array of permutation entropy values
        """
        n_channels = data.shape[0]
        entropy_values = np.zeros(n_channels)
        
        for ch in range(n_channels):
            entropy_values[ch] = perm_entropy(
                data[ch],
                order=self.params.perm_order,
                normalize=True
            )
            
        return entropy_values
        
    def compute_higuchi_fd(self, data: np.ndarray) -> np.ndarray:
        """
        Compute Higuchi Fractal Dimension for each channel.
        
        Args:
            data: EEG data of shape (n_channels, n_samples)
            
        Returns:
            Array of fractal dimension values
        """
        n_channels = data.shape[0]
        fd_values = np.zeros(n_channels)
        
        for ch in range(n_channels):
            # Normalize the data to have unit variance
            signal = data[ch].copy()
            signal = (signal - np.mean(signal)) / np.std(signal)
            
            # Convert to integer sequence for Higuchi FD
            signal = np.round(signal * 100).astype(int)
            
            fd_values[ch] = higuchi_fd(
                signal,
                kmax=self.params.higuchi_kmax
            )
            
        return fd_values
        
    def compute_dfa(self, data: np.ndarray) -> np.ndarray:
        """
        Compute Detrended Fluctuation Analysis for each channel.
        
        Args:
            data: EEG data of shape (n_channels, n_samples)
            
        Returns:
            Array of DFA exponents
        """
        n_channels = data.shape[0]
        dfa_values = np.zeros(n_channels)
        
        for ch in range(n_channels):
            # Normalize the data to have unit variance
            signal = data[ch].copy()
            signal = (signal - np.mean(signal)) / np.std(signal)
            
            # Convert to integer sequence for DFA
            signal = np.round(signal * 100).astype(int)
            
            dfa_values[ch] = detrended_fluctuation(signal)
            
        return dfa_values
        
    def compute_lzc(self, data: np.ndarray) -> np.ndarray:
        """
        Compute Lempel-Ziv Complexity for each channel.
        
        Args:
            data: EEG data of shape (n_channels, n_samples)
            
        Returns:
            Array of LZC values
        """
        n_channels = data.shape[0]
        lzc_values = np.zeros(n_channels)
        
        for ch in range(n_channels):
            # Binarize the signal using median
            binary = (data[ch] > np.median(data[ch])).astype(int)
            
            # Convert binary sequence to string
            binary_str = ''.join(map(str, binary))
            
            # Count unique substrings
            substrings = set()
            n = len(binary_str)
            
            for i in range(n):
                for j in range(i + 1, n + 1):
                    substrings.add(binary_str[i:j])
                    
            # Normalize by sequence length
            lzc_values[ch] = len(substrings) / n
            
        return lzc_values
        
    def _coarse_grain(self, data: np.ndarray, scale: int) -> np.ndarray:
        """Helper function to perform coarse-graining for multiscale entropy."""
        n = len(data) // scale * scale
        return np.mean(data[:n].reshape(-1, scale), axis=1)
        
    def analyze_window(self, window: np.ndarray) -> Dict:
        """
        Perform complete complexity analysis on a window of data.
        
        Args:
            window: EEG data window of shape (n_channels, n_samples)
            
        Returns:
            Dictionary containing all complexity metrics
        """
        return {
            'sample_entropy': self.compute_sample_entropy(window),
            'multiscale_entropy': self.compute_multiscale_entropy(window),
            'permutation_entropy': self.compute_permutation_entropy(window),
            'higuchi_fd': self.compute_higuchi_fd(window),
            'dfa': self.compute_dfa(window),
            'lzc': self.compute_lzc(window)
        }
