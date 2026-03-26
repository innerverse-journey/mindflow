"""
Spectral analysis module for EEG processing.
"""

import numpy as np
from scipy import signal
import pywt
from dataclasses import dataclass
from typing import Dict, List, Tuple, Optional

@dataclass
class SpectralParams:
    """Parameters for spectral analysis."""
    sampling_rate: int = 256
    window_func: str = 'hamming'
    nperseg: int = 256  # 1 second
    noverlap: int = 128  # 50% overlap
    nfft: Optional[int] = None
    
    # Frequency bands (Hz)
    bands: Dict[str, Tuple[float, float]] = None
    
    def __post_init__(self):
        if self.bands is None:
            self.bands = {
                'delta': (0.5, 4),
                'theta': (4, 8),
                'alpha': (8, 12),
                'beta': (12, 30),
                'gamma': (30, 100)
            }
            
class SpectralAnalyzer:
    """Class for spectral analysis of EEG signals."""
    
    def __init__(self, params: SpectralParams = None):
        self.params = params or SpectralParams()
        
    def compute_psd(self, data: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Compute Power Spectral Density using Welch's method.
        
        Args:
            data: EEG data of shape (n_channels, n_samples)
            
        Returns:
            Tuple of (frequencies, psd)
        """
        freqs, psd = signal.welch(
            data,
            fs=self.params.sampling_rate,
            window=self.params.window_func,
            nperseg=self.params.nperseg,
            noverlap=self.params.noverlap,
            nfft=self.params.nfft,
            axis=1
        )
        return freqs, psd
        
    def compute_band_powers(self, data: np.ndarray) -> Dict[str, np.ndarray]:
        """
        Compute average power in each frequency band.
        
        Args:
            data: EEG data of shape (n_channels, n_samples)
            
        Returns:
            Dictionary of band powers for each channel
        """
        freqs, psd = self.compute_psd(data)
        band_powers = {}
        
        for band_name, (fmin, fmax) in self.params.bands.items():
            # Find frequencies within band
            mask = (freqs >= fmin) & (freqs <= fmax)
            
            # Compute mean power in band
            band_power = np.mean(psd[:, mask], axis=1)
            band_powers[band_name] = band_power
            
        return band_powers
        
    def compute_relative_powers(self, data: np.ndarray) -> Dict[str, np.ndarray]:
        """
        Compute relative power in each frequency band.
        
        Args:
            data: EEG data of shape (n_channels, n_samples)
            
        Returns:
            Dictionary of relative powers for each channel
        """
        band_powers = self.compute_band_powers(data)
        total_power = sum(powers for powers in band_powers.values())
        
        relative_powers = {}
        for band_name, powers in band_powers.items():
            relative_powers[band_name] = powers / total_power
            
        return relative_powers
        
    def compute_dominant_frequency(self, data: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Compute dominant frequency for each channel.
        
        Args:
            data: EEG data of shape (n_channels, n_samples)
            
        Returns:
            Tuple of (frequencies, amplitudes)
        """
        freqs, psd = self.compute_psd(data)
        dominant_freqs = freqs[np.argmax(psd, axis=1)]
        dominant_amps = np.max(psd, axis=1)
        
        return dominant_freqs, dominant_amps
        
    def compute_spectral_entropy(self, data: np.ndarray) -> np.ndarray:
        """
        Compute spectral entropy for each channel.
        
        Args:
            data: EEG data of shape (n_channels, n_samples)
            
        Returns:
            Array of spectral entropy values
        """
        _, psd = self.compute_psd(data)
        
        # Normalize PSD
        psd_norm = psd / np.sum(psd, axis=1, keepdims=True)
        
        # Compute entropy
        entropy = -np.sum(psd_norm * np.log2(psd_norm + 1e-16), axis=1)
        
        return entropy
        
    def compute_wavelet_transform(self, data: np.ndarray, 
                                wavelet: str = 'morl') -> Dict[str, np.ndarray]:
        """
        Compute continuous wavelet transform.
        
        Args:
            data: EEG data of shape (n_channels, n_samples)
            wavelet: Wavelet to use (default: 'morl' for Morlet)
            
        Returns:
            Dictionary containing wavelet coefficients and frequencies
        """
        n_channels, n_samples = data.shape
        
        # Calculate scales for desired frequency bands
        freqs = np.linspace(0.5, 100, 100)  # 0.5 to 100 Hz
        scales = pywt.frequency2scale(wavelet, freqs, 1/self.params.sampling_rate)
        
        # Compute CWT for each channel
        coefficients = np.zeros((n_channels, len(scales), n_samples))
        for ch in range(n_channels):
            coefficients[ch] = np.abs(pywt.cwt(data[ch], scales, wavelet)[0])
            
        return {
            'coefficients': coefficients,
            'frequencies': freqs,
            'scales': scales
        }
        
    def analyze_window(self, window: np.ndarray) -> Dict:
        """
        Perform complete spectral analysis on a window of data.
        
        Args:
            window: EEG data window of shape (n_channels, n_samples)
            
        Returns:
            Dictionary containing all spectral metrics
        """
        return {
            'band_powers': self.compute_band_powers(window),
            'relative_powers': self.compute_relative_powers(window),
            'dominant_frequency': self.compute_dominant_frequency(window),
            'spectral_entropy': self.compute_spectral_entropy(window)
        }
