"""
Default Mode Network (DMN) analysis module
"""

import numpy as np
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass
from scipy import stats
from .spectral import SpectralAnalyzer

@dataclass
class DMNMetrics:
    """Container for DMN-related metrics"""
    alpha_theta_ratio: float
    frontal_parietal_coherence: float
    dmn_activity_score: float
    focus_score: float
    temporal_stability: float
    network_synchronization: float

class DMNAnalyzer:
    """Analyzes EEG data for DMN activity patterns"""
    
    # Define electrode pairs for DMN analysis
    # Using 10-20 system electrode positions
    DMN_PAIRS = [
        ('Fp1', 'P3'),  # Left frontal-parietal
        ('Fp2', 'P4'),  # Right frontal-parietal
        ('F3', 'P3'),   # Left dorsal
        ('F4', 'P4'),   # Right dorsal
    ]
    
    def __init__(self, sampling_rate: int = 256, window_size: float = 4.0):
        self.sampling_rate = sampling_rate
        self.window_size = window_size
        self.spectral = SpectralAnalyzer(sampling_rate, window_size)
        self.baseline_metrics = None
        
    def compute_coherence(self, data: np.ndarray, ch1_idx: int, ch2_idx: int) -> float:
        """Compute coherence between two channels"""
        return self.spectral.compute_coherence(data[ch1_idx], data[ch2_idx])
        
    def compute_dmn_metrics(self, eeg_data: np.ndarray, 
                          channel_map: Dict[str, int]) -> DMNMetrics:
        """
        Compute all DMN-related metrics from EEG data
        
        Args:
            eeg_data: EEG data (channels x samples)
            channel_map: Mapping from channel names to indices
            
        Returns:
            DMNMetrics object containing all computed metrics
        """
        # Compute band powers
        powers = self.spectral.compute_band_powers(eeg_data)
        
        # Calculate alpha/theta ratio
        alpha_theta_ratio = powers['alpha'] / powers['theta']
        
        # Compute frontal-parietal coherence
        coherence_values = []
        for ch1_name, ch2_name in self.DMN_PAIRS:
            if ch1_name in channel_map and ch2_name in channel_map:
                ch1_idx = channel_map[ch1_name]
                ch2_idx = channel_map[ch2_name]
                coherence_values.append(
                    self.compute_coherence(eeg_data, ch1_idx, ch2_idx)
                )
        
        frontal_parietal_coherence = np.mean(coherence_values) if coherence_values else 0.0
        
        # Compute temporal stability
        window_size = int(self.window_size * self.sampling_rate)
        n_windows = eeg_data.shape[1] // window_size
        window_powers = []
        
        for i in range(n_windows):
            start = i * window_size
            end = start + window_size
            window_data = eeg_data[:, start:end]
            window_powers.append(self.spectral.compute_band_powers(window_data))
        
        # Calculate stability as inverse of variance in alpha and theta powers
        alpha_stability = 1.0 / (np.std([wp['alpha'] for wp in window_powers]) + 1e-6)
        theta_stability = 1.0 / (np.std([wp['theta'] for wp in window_powers]) + 1e-6)
        temporal_stability = np.mean([alpha_stability, theta_stability])
        
        # Compute network synchronization
        phase_sync = self._compute_phase_synchronization(eeg_data, channel_map)
        
        # Calculate DMN activity score
        # Lower score indicates less DMN activity (desired during meditation)
        dmn_activity_score = np.mean([
            1.0 - alpha_theta_ratio / 2.0,  # Lower ratio indicates more DMN activity
            frontal_parietal_coherence,     # Higher coherence indicates more DMN activity
            1.0 - temporal_stability / 2.0,  # Lower stability indicates more DMN activity
        ])
        
        # Calculate focus score (inverse of DMN activity)
        focus_score = 1.0 - dmn_activity_score
        
        return DMNMetrics(
            alpha_theta_ratio=alpha_theta_ratio,
            frontal_parietal_coherence=frontal_parietal_coherence,
            dmn_activity_score=dmn_activity_score,
            focus_score=focus_score,
            temporal_stability=temporal_stability,
            network_synchronization=phase_sync
        )
    
    def _compute_phase_synchronization(self, data: np.ndarray, 
                                     channel_map: Dict[str, int]) -> float:
        """
        Compute phase synchronization between DMN nodes
        
        Args:
            data: EEG data (channels x samples)
            channel_map: Mapping from channel names to indices
            
        Returns:
            Phase synchronization index (0-1)
        """
        sync_values = []
        
        for ch1_name, ch2_name in self.DMN_PAIRS:
            if ch1_name in channel_map and ch2_name in channel_map:
                ch1_idx = channel_map[ch1_name]
                ch2_idx = channel_map[ch2_name]
                
                # Extract alpha band signals
                alpha_low, alpha_high = self.spectral.FREQ_BANDS['alpha']
                nyquist = self.sampling_rate / 2
                b, a = stats.butter(3, [alpha_low/nyquist, alpha_high/nyquist], 
                                  btype='band')
                
                # Filter signals
                ch1_alpha = stats.filtfilt(b, a, data[ch1_idx])
                ch2_alpha = stats.filtfilt(b, a, data[ch2_idx])
                
                # Extract instantaneous phases
                ch1_phase = np.angle(stats.hilbert(ch1_alpha))
                ch2_phase = np.angle(stats.hilbert(ch2_alpha))
                
                # Compute phase difference
                phase_diff = ch1_phase - ch2_phase
                
                # Compute synchronization index
                sync = np.abs(np.mean(np.exp(1j * phase_diff)))
                sync_values.append(sync)
        
        return np.mean(sync_values) if sync_values else 0.0
        
    def set_baseline(self, baseline_data: np.ndarray, channel_map: Dict[str, int]):
        """Set baseline metrics for comparison"""
        self.baseline_metrics = self.compute_dmn_metrics(baseline_data, channel_map)
        
    def compare_to_baseline(self, current_metrics: DMNMetrics) -> Dict[str, float]:
        """
        Compare current metrics to baseline
        
        Returns:
            Dictionary of relative changes in metrics
        """
        if self.baseline_metrics is None:
            raise ValueError("Baseline metrics not set")
        
        return {
            'alpha_theta_ratio_change': (
                current_metrics.alpha_theta_ratio / 
                self.baseline_metrics.alpha_theta_ratio - 1.0
            ),
            'coherence_change': (
                current_metrics.frontal_parietal_coherence / 
                self.baseline_metrics.frontal_parietal_coherence - 1.0
            ),
            'dmn_activity_change': (
                current_metrics.dmn_activity_score / 
                self.baseline_metrics.dmn_activity_score - 1.0
            ),
            'focus_score_change': (
                current_metrics.focus_score / 
                self.baseline_metrics.focus_score - 1.0
            ),
            'stability_change': (
                current_metrics.temporal_stability /
                self.baseline_metrics.temporal_stability - 1.0
            ),
            'synchronization_change': (
                current_metrics.network_synchronization /
                self.baseline_metrics.network_synchronization - 1.0
            )
        }
