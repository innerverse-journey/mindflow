"""
Spectral analysis module for EEG data
"""

import numpy as np
from typing import Dict, List, Tuple, Optional
from scipy import signal
from dataclasses import dataclass
from sklearn.preprocessing import StandardScaler

@dataclass
class SpectralMetrics:
    """Container for spectral analysis metrics"""
    band_powers: Dict[str, float]
    coherence: Optional[Dict[str, float]] = None
    cross_frequency_coupling: Optional[Dict[str, float]] = None

class SpectralAnalyzer:
    """Handles spectral analysis of EEG data"""
    
    FREQ_BANDS = {
        'delta': (0.5, 4),
        'theta': (4, 8),
        'alpha': (8, 12),
        'beta': (12, 30),
        'gamma': (30, 100)
    }
    
    def __init__(self, sampling_rate: int = 256, window_size: float = 4.0):
        self.sampling_rate = sampling_rate
        self.window_size = window_size
        self.window_samples = int(window_size * sampling_rate)
        self._scaler = StandardScaler()
        
    def compute_psd(self, data: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Compute Power Spectral Density using Welch's method"""
        freqs, psd = signal.welch(data, 
                                fs=self.sampling_rate,
                                nperseg=self.window_samples,
                                noverlap=self.window_samples//2)
        return freqs, psd
        
    def compute_band_powers(self, data: np.ndarray) -> Dict[str, float]:
        """Compute power in each frequency band"""
        freqs, psd = self.compute_psd(data)
        powers = {}
        
        for band_name, (low_freq, high_freq) in self.FREQ_BANDS.items():
            mask = (freqs >= low_freq) & (freqs <= high_freq)
            powers[band_name] = np.mean(psd[mask])
            
        return powers
        
    def compute_coherence(self, data1: np.ndarray, data2: np.ndarray, band: str = None) -> float:
        """
        Compute magnitude squared coherence between two signals
        
        Args:
            data1: First EEG channel data
            data2: Second EEG channel data
            band: Optional frequency band to focus on
            
        Returns:
            Coherence value between 0 and 1
        """
        freqs, coherence = signal.coherence(data1, data2, fs=self.sampling_rate,
                                          nperseg=self.window_samples,
                                          noverlap=self.window_samples//2)
        
        if band is not None:
            low_freq, high_freq = self.FREQ_BANDS[band]
            mask = (freqs >= low_freq) & (freqs <= high_freq)
            return np.mean(coherence[mask])
        
        return np.mean(coherence)
    
    def compute_cross_frequency_coupling(self, data: np.ndarray, 
                                       phase_band: str, 
                                       amplitude_band: str) -> float:
        """
        Compute phase-amplitude coupling between two frequency bands
        
        Args:
            data: EEG data
            phase_band: Band name for phase calculation
            amplitude_band: Band name for amplitude calculation
            
        Returns:
            Coupling strength value
        """
        # Extract phase of lower frequency band
        phase_low, phase_high = self.FREQ_BANDS[phase_band]
        phase_filtered = self._bandpass_filter(data, phase_low, phase_high)
        phase = np.angle(signal.hilbert(phase_filtered))
        
        # Extract amplitude envelope of higher frequency band
        amp_low, amp_high = self.FREQ_BANDS[amplitude_band]
        amp_filtered = self._bandpass_filter(data, amp_low, amp_high)
        amplitude = np.abs(signal.hilbert(amp_filtered))
        
        # Compute modulation index
        n_bins = 18  # Number of phase bins
        phase_bins = np.linspace(-np.pi, np.pi, n_bins+1)
        mean_amp = np.zeros(n_bins)
        
        for i in range(n_bins):
            mask = (phase >= phase_bins[i]) & (phase < phase_bins[i+1])
            mean_amp[i] = np.mean(amplitude[mask])
        
        # Normalize amplitude distribution
        mean_amp = mean_amp / np.sum(mean_amp)
        
        # Compute Kullback-Leibler divergence from uniform distribution
        uniform_dist = np.ones(n_bins) / n_bins
        kl_div = np.sum(mean_amp * np.log(mean_amp / uniform_dist))
        
        return kl_div
    
    def _bandpass_filter(self, data: np.ndarray, low_freq: float, high_freq: float) -> np.ndarray:
        """Apply bandpass filter to the data"""
        nyquist = self.sampling_rate / 2
        b, a = signal.butter(3, [low_freq/nyquist, high_freq/nyquist], btype='band')
        return signal.filtfilt(b, a, data)
    
    def compute_all_metrics(self, data: np.ndarray, 
                          channel_pairs: List[Tuple[int, int]] = None) -> SpectralMetrics:
        """
        Compute all spectral metrics for the given data
        
        Args:
            data: EEG data (channels x samples)
            channel_pairs: List of channel index pairs for coherence calculation
            
        Returns:
            SpectralMetrics object containing all computed metrics
        """
        metrics = SpectralMetrics(
            band_powers=self.compute_band_powers(data),
            coherence={},
            cross_frequency_coupling={}
        )
        
        # Compute coherence for specified channel pairs
        if channel_pairs:
            for i, j in channel_pairs:
                pair_name = f"ch{i}-ch{j}"
                metrics.coherence[pair_name] = self.compute_coherence(data[i], data[j])
        
        # Compute cross-frequency coupling
        for phase_band in ['delta', 'theta', 'alpha']:
            for amp_band in ['beta', 'gamma']:
                coupling_name = f"{phase_band}-{amp_band}"
                metrics.cross_frequency_coupling[coupling_name] = \
                    self.compute_cross_frequency_coupling(data, phase_band, amp_band)
        
        return metrics
