"""Signal processing module for EEG data analysis."""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Any
import numpy as np
from scipy import signal
import antropy as ant
import pywt

@dataclass
class ProcessingParams:
    """Parameters for EEG signal processing."""
    sampling_rate: int = 256
    window_size: float = 4.0  # seconds
    overlap: float = 0.5  # 50% overlap
    bands: Dict[str, List[float]] = field(default_factory=lambda: {
        'delta': [0.5, 4],
        'theta': [4, 8],
        'alpha': [8, 13],
        'beta': [13, 30],
        'gamma': [30, 100]
    })

class SignalProcessor:
    """Processes EEG signals to extract features and metrics."""
    
    def __init__(self, params: Optional[ProcessingParams] = None):
        """Initialize signal processor.
        
        Args:
            params: Optional processing parameters
        """
        self.params = params or ProcessingParams()
    
    def process_window(self, data: np.ndarray) -> Dict[str, Any]:
        """Process a window of EEG data.
        
        Args:
            data: Raw EEG data array (channels x samples)
            
        Returns:
            Dictionary of computed metrics
        """
        # Preprocess data
        clean_data = self.preprocess(data)
        
        # Compute basic metrics
        band_powers = self.compute_band_powers(clean_data)
        
        # Compute additional metrics
        metrics = {
            **band_powers,
            'dominant_frequency': self.get_dominant_frequency(clean_data),
            'variability_level': self.get_variability_level(clean_data),
            'amplitude_level': self.get_amplitude_level(clean_data),
            'quality_score': self.compute_quality_score(clean_data),
            'meditation_score': self.compute_meditation_score(band_powers),
            'focus_level': self.compute_focus_level(band_powers),
            'relaxation_level': self.compute_relaxation_level(band_powers)
        }
        
        return metrics
    
    def preprocess(self, data: np.ndarray) -> np.ndarray:
        """Preprocess raw EEG data.
        
        Args:
            data: Raw EEG data array
            
        Returns:
            Preprocessed data
        """
        # Apply bandpass filter (0.5-100 Hz)
        nyquist = self.params.sampling_rate / 2
        b, a = signal.butter(4, [0.5/nyquist, 100/nyquist], btype='band')
        filtered_data = signal.filtfilt(b, a, data, axis=1)
        
        # Remove line noise (50/60 Hz)
        b, a = signal.iirnotch(60, 30, self.params.sampling_rate)
        clean_data = signal.filtfilt(b, a, filtered_data, axis=1)
        
        return clean_data
    
    def compute_band_powers(self, data: np.ndarray) -> Dict[str, float]:
        """Compute power in different frequency bands.
        
        Args:
            data: Preprocessed EEG data
            
        Returns:
            Dictionary of band powers
        """
        powers = {}
        
        # Compute power spectrum
        freqs, psd = signal.welch(data, fs=self.params.sampling_rate, nperseg=self.params.sampling_rate)
        
        # Calculate average power in each band
        for band_name, (fmin, fmax) in self.params.bands.items():
            freq_mask = (freqs >= fmin) & (freqs <= fmax)
            band_power = np.mean(psd[:, freq_mask])
            powers[f'{band_name}_power'] = float(band_power)
        
        return powers
    
    def get_dominant_frequency(self, data: np.ndarray) -> str:
        """Get dominant frequency band.
        
        Args:
            data: Preprocessed EEG data
            
        Returns:
            Name of dominant frequency band
        """
        # Compute band powers
        powers = self.compute_band_powers(data)
        
        # Find band with maximum power
        max_power = 0
        dominant_band = 'unknown'
        
        for band in self.params.bands.keys():
            power = powers.get(f'{band}_power', 0)
            if power > max_power:
                max_power = power
                dominant_band = band
        
        return dominant_band
    
    def get_variability_level(self, data: np.ndarray) -> str:
        """Get signal variability level.
        
        Args:
            data: Preprocessed EEG data
            
        Returns:
            Variability level (low/moderate/high)
        """
        # Compute coefficient of variation
        cv = np.std(data) / np.mean(np.abs(data))
        
        if cv < 0.5:
            return 'low'
        elif cv < 1.0:
            return 'moderate'
        else:
            return 'high'
    
    def get_amplitude_level(self, data: np.ndarray) -> str:
        """Get signal amplitude level.
        
        Args:
            data: Preprocessed EEG data
            
        Returns:
            Amplitude level (low/moderate/high)
        """
        # Compute RMS amplitude
        rms = np.sqrt(np.mean(data**2))
        
        if rms < 10:
            return 'low'
        elif rms < 30:
            return 'moderate'
        else:
            return 'high'
    
    def compute_quality_score(self, data: np.ndarray) -> float:
        """Compute signal quality score.
        
        Args:
            data: Preprocessed EEG data
            
        Returns:
            Quality score (0-100)
        """
        # Check for flat or noisy signals
        if np.std(data) < 0.1 or np.std(data) > 100:
            return 0.0
        
        # Compute various quality metrics
        scores = []
        
        # Signal-to-noise ratio
        signal_power = np.mean(data**2)
        noise_power = np.var(np.diff(data, axis=1))
        snr = 10 * np.log10(signal_power / noise_power) if noise_power > 0 else 0
        scores.append(min(100, max(0, snr * 5)))
        
        # Line noise
        freqs, psd = signal.welch(data, fs=self.params.sampling_rate)
        line_freq_mask = (freqs >= 59) & (freqs <= 61)
        line_noise = np.mean(psd[:, line_freq_mask])
        scores.append(100 * (1 - min(1, line_noise / signal_power)))
        
        return float(np.mean(scores))
    
    def compute_meditation_score(self, band_powers: Dict[str, float]) -> float:
        """Compute overall meditation score.
        
        Args:
            band_powers: Dictionary of band powers
            
        Returns:
            Meditation score (0-100)
        """
        # Higher alpha and theta, lower beta and gamma indicate meditation
        alpha = band_powers.get('alpha_power', 0)
        theta = band_powers.get('theta_power', 0)
        beta = band_powers.get('beta_power', 0)
        gamma = band_powers.get('gamma_power', 0)
        
        meditation_ratio = (alpha + theta) / (beta + gamma) if (beta + gamma) > 0 else 0
        return float(min(100, meditation_ratio * 50))
    
    def compute_focus_level(self, band_powers: Dict[str, float]) -> float:
        """Compute focus level.
        
        Args:
            band_powers: Dictionary of band powers
            
        Returns:
            Focus level (0-100)
        """
        # Higher beta/theta ratio indicates focus
        beta = band_powers.get('beta_power', 0)
        theta = band_powers.get('theta_power', 0)
        
        focus_ratio = beta / theta if theta > 0 else 0
        return float(min(100, focus_ratio * 50))
    
    def compute_relaxation_level(self, band_powers: Dict[str, float]) -> float:
        """Compute relaxation level.
        
        Args:
            band_powers: Dictionary of band powers
            
        Returns:
            Relaxation level (0-100)
        """
        # Higher alpha/beta ratio indicates relaxation
        alpha = band_powers.get('alpha_power', 0)
        beta = band_powers.get('beta_power', 0)
        
        relaxation_ratio = alpha / beta if beta > 0 else 0
        return float(min(100, relaxation_ratio * 50))
    
    def compute_entropy_measures(self, data: np.ndarray) -> Dict[str, float]:
        """Compute various entropy measures.
        
        Args:
            data: Preprocessed EEG data
            
        Returns:
            Dictionary of entropy values
        """
        entropy_values = {}
        
        for ch_data in data:
            # Sample entropy
            entropy_values['sample_entropy'] = float(ant.sample_entropy(ch_data))
            
            # Permutation entropy
            entropy_values['permutation_entropy'] = float(ant.perm_entropy(ch_data))
            
            # Spectral entropy
            entropy_values['spectral_entropy'] = float(ant.spectral_entropy(
                ch_data, self.params.sampling_rate, method='welch'
            ))
        
        return entropy_values
    
    def compute_fractal_measures(self, data: np.ndarray) -> Dict[str, float]:
        """Compute fractal measures.
        
        Args:
            data: Preprocessed EEG data
            
        Returns:
            Dictionary of fractal measures
        """
        fractal_measures = {}
        
        for ch_data in data:
            # Higuchi fractal dimension
            fractal_measures['higuchi_fd'] = float(ant.higuchi_fd(ch_data))
            
            # Detrended fluctuation analysis
            fractal_measures['dfa_exponent'] = float(ant.detrended_fluctuation(ch_data))
        
        return fractal_measures
