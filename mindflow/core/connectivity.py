"""
Connectivity analysis module for EEG processing.
Analyzes relationships between different EEG channels.
"""

import numpy as np
from scipy import signal
from dataclasses import dataclass
from typing import Dict, List, Tuple, Optional
import mne
from mne_connectivity import spectral_connectivity_time

@dataclass
class ConnectivityParams:
    """Parameters for connectivity analysis."""
    sampling_rate: int = 256
    window_size: float = 4.0  # seconds
    overlap: float = 0.5  # 50% overlap
    frequency_bands: Dict[str, Tuple[float, float]] = None
    
    def __post_init__(self):
        if self.frequency_bands is None:
            self.frequency_bands = {
                'theta': (4, 8),
                'alpha': (8, 12),
                'beta': (12, 30)
            }

class ConnectivityAnalyzer:
    """Class for analyzing connectivity between EEG channels."""
    
    def __init__(self, params: ConnectivityParams = None):
        self.params = params or ConnectivityParams()
        self.channel_pairs = [
            (0, 1),  # TP9-AF7 (Left hemisphere)
            (2, 3),  # AF8-TP10 (Right hemisphere)
            (1, 2),  # AF7-AF8 (Frontal)
            (0, 3)   # TP9-TP10 (Posterior)
        ]
        
    def compute_coherence(self, data: np.ndarray) -> Dict[str, np.ndarray]:
        """
        Compute coherence between channel pairs for each frequency band.
        
        Args:
            data: EEG data of shape (n_channels, n_samples)
            
        Returns:
            Dictionary of coherence values for each band and channel pair
        """
        n_channels = data.shape[0]
        coherence_values = {}
        
        for band_name, (fmin, fmax) in self.params.frequency_bands.items():
            # Initialize coherence matrix for this band
            band_coherence = np.zeros((n_channels, n_channels))
            
            for i, j in self.channel_pairs:
                # Compute cross-spectral density
                f, Cxy = signal.coherence(
                    data[i], 
                    data[j],
                    fs=self.params.sampling_rate,
                    nperseg=int(self.params.window_size * self.params.sampling_rate),
                    noverlap=int(self.params.window_size * self.params.sampling_rate * self.params.overlap)
                )
                
                # Get mean coherence in frequency band
                mask = (f >= fmin) & (f <= fmax)
                mean_coherence = np.mean(Cxy[mask])
                
                # Store in matrix
                band_coherence[i, j] = mean_coherence
                band_coherence[j, i] = mean_coherence
                
            coherence_values[band_name] = band_coherence
            
        return coherence_values
        
    def compute_phase_lag_index(self, data: np.ndarray) -> Dict[str, np.ndarray]:
        """
        Compute weighted Phase Lag Index (wPLI) between channel pairs.
        
        Args:
            data: EEG data of shape (n_channels, n_samples)
            
        Returns:
            Dictionary of wPLI values for each band
        """
        # Create epochs from the continuous data
        n_samples = data.shape[1]
        window_samples = int(self.params.window_size * self.params.sampling_rate)
        step_samples = int(window_samples * (1 - self.params.overlap))
        n_windows = (n_samples - window_samples) // step_samples + 1
        
        # Reshape data into epochs
        epochs_data = []
        for i in range(n_windows):
            start = i * step_samples
            end = start + window_samples
            if end <= n_samples:
                epochs_data.append(data[:, start:end])
        
        # Convert to 3D array (n_epochs, n_channels, n_samples)
        epochs_data = np.array(epochs_data)
        
        wpli_values = {}
        for band_name, (fmin, fmax) in self.params.frequency_bands.items():
            # Create frequency vector
            freqs = np.linspace(fmin, fmax, num=10)  # 10 frequency points per band
            
            # Compute wPLI
            con = spectral_connectivity_time(
                epochs_data,
                freqs=freqs,
                method='wpli',
                mode='multitaper',
                faverage=True,
                n_jobs=1,
                sfreq=self.params.sampling_rate
            )
            
            # Get the connectivity matrix and average over epochs
            wpli_values[band_name] = con.get_data().mean(axis=0)
            
        return wpli_values
        
    def compute_signal_diversity(self, data: np.ndarray) -> Dict[str, float]:
        """
        Compute signal diversity measures between channels.
        
        Args:
            data: EEG data of shape (n_channels, n_samples)
            
        Returns:
            Dictionary of diversity metrics
        """
        # Normalize data
        data_norm = (data - np.mean(data, axis=1, keepdims=True)) / np.std(data, axis=1, keepdims=True)
        
        # Compute correlation matrix
        corr_matrix = np.corrcoef(data_norm)
        
        # Compute eigenvalues of correlation matrix
        eigenvalues = np.linalg.eigvals(corr_matrix)
        eigenvalues = np.real(eigenvalues)  # Take real part
        
        # Calculate diversity measures
        total_variance = np.sum(eigenvalues)
        participation_ratio = (total_variance ** 2) / np.sum(eigenvalues ** 2)
        
        # Calculate integration (mean of absolute correlations)
        integration = np.mean(np.abs(corr_matrix[np.triu_indices_from(corr_matrix, k=1)]))
        
        return {
            'participation_ratio': participation_ratio,
            'integration': integration,
            'eigenvalue_spectrum': eigenvalues
        }
        
    def compute_front_back_symmetry(self, data: np.ndarray) -> Dict[str, float]:
        """
        Compute symmetry measures between front and back channels.
        
        Args:
            data: EEG data of shape (n_channels, n_samples)
            
        Returns:
            Dictionary of symmetry metrics
        """
        # Left hemisphere (TP9-AF7)
        left_correlation = np.corrcoef(data[0], data[1])[0, 1]
        
        # Right hemisphere (AF8-TP10)
        right_correlation = np.corrcoef(data[2], data[3])[0, 1]
        
        # Front channels (AF7-AF8)
        front_correlation = np.corrcoef(data[1], data[2])[0, 1]
        
        # Back channels (TP9-TP10)
        back_correlation = np.corrcoef(data[0], data[3])[0, 1]
        
        # Compute amplitude differences
        left_amp_diff = np.mean(np.abs(data[0] - data[1]))
        right_amp_diff = np.mean(np.abs(data[2] - data[3]))
        front_amp_diff = np.mean(np.abs(data[1] - data[2]))
        back_amp_diff = np.mean(np.abs(data[0] - data[3]))
        
        return {
            'left_symmetry': {
                'correlation': left_correlation,
                'amplitude_difference': left_amp_diff
            },
            'right_symmetry': {
                'correlation': right_correlation,
                'amplitude_difference': right_amp_diff
            },
            'front_symmetry': {
                'correlation': front_correlation,
                'amplitude_difference': front_amp_diff
            },
            'back_symmetry': {
                'correlation': back_correlation,
                'amplitude_difference': back_amp_diff
            }
        }
        
    def analyze_window(self, window: np.ndarray) -> Dict:
        """
        Perform complete connectivity analysis on a window of data.
        
        Args:
            window: EEG data window of shape (n_channels, n_samples)
            
        Returns:
            Dictionary containing all connectivity metrics
        """
        return {
            'coherence': self.compute_coherence(window),
            'phase_lag_index': self.compute_phase_lag_index(window),
            'signal_diversity': self.compute_signal_diversity(window),
            'symmetry': self.compute_front_back_symmetry(window)
        }
