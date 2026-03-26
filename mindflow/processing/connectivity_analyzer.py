"""Connectivity analysis module for EEG data."""

from dataclasses import dataclass, field
from typing import Dict, List, Tuple, Optional, Any
import numpy as np
from scipy import signal
import mne
from mne_connectivity import spectral_connectivity_epochs
import warnings

@dataclass
class ConnectivityParams:
    """Parameters for EEG connectivity analysis."""
    sampling_rate: int = 256
    window_size: float = 4.0  # seconds
    overlap: float = 0.5  # 50% overlap
    freq_bands: Dict[str, Tuple[float, float]] = field(default_factory=lambda: {
        'theta': (4, 8),
        'alpha': (8, 13),
        'beta': (13, 30)
    })
    channel_pairs: Dict[str, List[Tuple[str, str]]] = field(default_factory=lambda: {
        'frontal': [('AF7', 'AF8')],
        'temporal': [('TP9', 'TP10')],
        'cross': [('AF7', 'TP9'), ('AF8', 'TP10')]
    })
    methods: List[str] = field(default_factory=lambda: ['coh', 'plv'])
    n_jobs: int = 1

class ConnectivityAnalyzer:
    """Analyzes EEG connectivity between channels."""
    
    def __init__(self, params: Optional[ConnectivityParams] = None):
        """Initialize connectivity analyzer.
        
        Args:
            params: Optional connectivity parameters
        """
        self.params = params or ConnectivityParams()
    
    def compute_coherence(self, data: np.ndarray, ch_names: List[str]) -> Dict[str, float]:
        """Compute coherence between channel pairs.
        
        Args:
            data: Preprocessed EEG data array (n_channels x n_samples)
            ch_names: Channel names
            
        Returns:
            Dictionary of coherence values
        """
        # Create MNE Info object
        info = mne.create_info(ch_names=ch_names, sfreq=self.params.sampling_rate, ch_types=['eeg'] * len(ch_names))
        
        # Reshape data into epochs
        # If data is too short for multiple epochs, use single epoch
        window_samples = int(self.params.window_size * self.params.sampling_rate)
        n_epochs = max(1, data.shape[1] // window_samples)
        
        # Pad data if needed for single epoch
        if n_epochs == 1 and data.shape[1] < window_samples:
            pad_width = window_samples - data.shape[1]
            data = np.pad(data, ((0, 0), (0, pad_width)), mode='reflect')
        
        # Reshape data into epochs (n_epochs x n_channels x n_samples)
        epochs_data = data[:, :n_epochs*window_samples].reshape(n_epochs, len(ch_names), -1)
        
        # Ensure data is in the correct shape (n_epochs x n_channels x n_times)
        if len(epochs_data.shape) == 2:
            epochs_data = epochs_data.reshape(1, *epochs_data.shape)
        
        # Create MNE Epochs object
        epochs = mne.EpochsArray(epochs_data, info)
        
        # Initialize results dictionary
        results = {}
        
        try:
            # Create indices for all channel pairs
            indices = ([], [])  # Two lists for channel indices
            for pair_type, pairs in self.params.channel_pairs.items():
                for pair in pairs:
                    try:
                        ch1_idx = ch_names.index(pair[0])
                        ch2_idx = ch_names.index(pair[1])
                        indices[0].append(ch1_idx)
                        indices[1].append(ch2_idx)
                    except ValueError as e:
                        print(f"Warning: Channel pair {pair} not found in data: {str(e)}")
            
            # Convert lists to arrays
            indices = (np.array(indices[0]), np.array(indices[1]))
            
            # Compute connectivity for each frequency band
            for band_name, (fmin, fmax) in self.params.freq_bands.items():
                try:
                    # Suppress RuntimeWarning about Annotations
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore", RuntimeWarning)
                        
                        # Compute spectral connectivity with specific indices
                        con = spectral_connectivity_epochs(
                            epochs,
                            method=self.params.methods,
                            indices=indices,  # Pass as tuple of arrays
                            mode='multitaper',
                            sfreq=self.params.sampling_rate,
                            fmin=fmin,
                            fmax=fmax,
                            faverage=True,
                            n_jobs=self.params.n_jobs
                        )
                    
                    # Extract coherence values for each channel pair
                    pair_idx = 0
                    for pair_type, pairs in self.params.channel_pairs.items():
                        for pair in pairs:
                            try:
                                # Get coherence value
                                coh_idx = self.params.methods.index('coh')
                                pair_key = f'{band_name}_{pair_type}_{pair[0]}_{pair[1]}_coh'
                                results[pair_key] = float(con[coh_idx].get_data()[pair_idx])
                                
                                # Get PLV value if available
                                if 'plv' in self.params.methods:
                                    plv_idx = self.params.methods.index('plv')
                                    pair_key = f'{band_name}_{pair_type}_{pair[0]}_{pair[1]}_plv'
                                    results[pair_key] = float(con[plv_idx].get_data()[pair_idx])
                                
                                pair_idx += 1
                                    
                            except (IndexError, ValueError) as e:
                                print(f"Warning: Error computing connectivity for pair {pair}: {str(e)}")
                                results[f'{band_name}_{pair_type}_{pair[0]}_{pair[1]}_coh'] = 0.0
                                if 'plv' in self.params.methods:
                                    results[f'{band_name}_{pair_type}_{pair[0]}_{pair[1]}_plv'] = 0.0
                                    
                except Exception as e:
                    print(f"Warning: Error computing connectivity for band {band_name}: {str(e)}")
                    # Set default values for this frequency band
                    for pair_type, pairs in self.params.channel_pairs.items():
                        for pair in pairs:
                            results[f'{band_name}_{pair_type}_{pair[0]}_{pair[1]}_coh'] = 0.0
                            if 'plv' in self.params.methods:
                                results[f'{band_name}_{pair_type}_{pair[0]}_{pair[1]}_plv'] = 0.0
                    
        except Exception as e:
            print(f"Warning: Error in connectivity computation: {str(e)}")
            # Return default values if computation fails
            for band_name in self.params.freq_bands:
                for pair_type, pairs in self.params.channel_pairs.items():
                    for pair in pairs:
                        results[f'{band_name}_{pair_type}_{pair[0]}_{pair[1]}_coh'] = 0.0
                        if 'plv' in self.params.methods:
                            results[f'{band_name}_{pair_type}_{pair[0]}_{pair[1]}_plv'] = 0.0
        
        return results
    
    def compute_phase_lag_index(self, data: np.ndarray, ch_names: List[str]) -> Dict[str, float]:
        """Compute phase lag index between channel pairs.
        
        Args:
            data: Preprocessed EEG data array (n_channels x n_samples)
            ch_names: Channel names
            
        Returns:
            Dictionary of PLI values
        """
        results = {}
        
        try:
            # Compute analytic signal for each channel
            analytic_signal = signal.hilbert(data, axis=1)
            phase = np.angle(analytic_signal)
            
            # Compute PLI for each channel pair and frequency band
            for band_name, (fmin, fmax) in self.params.freq_bands.items():
                # Filter data to frequency band
                nyquist = self.params.sampling_rate / 2
                b, a = signal.butter(4, [fmin/nyquist, fmax/nyquist], btype='band')
                band_phase = signal.filtfilt(b, a, phase, axis=1)
                
                for pair_type, pairs in self.params.channel_pairs.items():
                    for pair in pairs:
                        try:
                            ch1_idx = ch_names.index(pair[0])
                            ch2_idx = ch_names.index(pair[1])
                            
                            # Compute phase difference
                            phase_diff = band_phase[ch1_idx] - band_phase[ch2_idx]
                            
                            # Compute PLI
                            pli = np.abs(np.mean(np.sign(np.sin(phase_diff))))
                            results[f'{band_name}_{pair_type}_{pair[0]}_{pair[1]}_pli'] = float(pli)
                            
                        except (IndexError, ValueError) as e:
                            print(f"Warning: Error computing PLI for pair {pair}: {str(e)}")
                            results[f'{band_name}_{pair_type}_{pair[0]}_{pair[1]}_pli'] = 0.0
                            
        except Exception as e:
            print(f"Warning: Error in PLI computation: {str(e)}")
            # Return default values if computation fails
            for band_name in self.params.freq_bands:
                for pair_type, pairs in self.params.channel_pairs.items():
                    for pair in pairs:
                        results[f'{band_name}_{pair_type}_{pair[0]}_{pair[1]}_pli'] = 0.0
        
        return results
    
    def compute_brain_symmetry(self, data: np.ndarray, ch_names: List[str]) -> Dict[str, float]:
        """Compute brain symmetry index between hemispheres.
        
        Args:
            data: Preprocessed EEG data array (n_channels x n_samples)
            ch_names: Channel names
            
        Returns:
            Dictionary of symmetry indices
        """
        results = {}
        
        try:
            # Define symmetric channel pairs
            symmetric_pairs = [
                ('AF7', 'AF8'),  # Frontal
                ('TP9', 'TP10')  # Temporal
            ]
            
            # Compute power spectrum for each channel
            freqs, psd = signal.welch(data, fs=self.params.sampling_rate)
            
            # Compute symmetry for each frequency band
            for band_name, (fmin, fmax) in self.params.freq_bands.items():
                freq_mask = (freqs >= fmin) & (freqs <= fmax)
                
                for left_ch, right_ch in symmetric_pairs:
                    try:
                        left_idx = ch_names.index(left_ch)
                        right_idx = ch_names.index(right_ch)
                        
                        # Get band power for each channel
                        left_power = np.mean(psd[left_idx, freq_mask])
                        right_power = np.mean(psd[right_idx, freq_mask])
                        
                        # Compute symmetry index
                        total_power = left_power + right_power
                        if total_power > 0:
                            symmetry = 1 - abs(left_power - right_power) / total_power
                        else:
                            symmetry = 0
                        
                        results[f'{band_name}_{left_ch}_{right_ch}_symmetry'] = float(symmetry)
                        
                    except (IndexError, ValueError) as e:
                        print(f"Warning: Error computing symmetry for pair {(left_ch, right_ch)}: {str(e)}")
                        results[f'{band_name}_{left_ch}_{right_ch}_symmetry'] = 0.0
                        
        except Exception as e:
            print(f"Warning: Error in symmetry computation: {str(e)}")
            # Return default values if computation fails
            for band_name in self.params.freq_bands:
                for left_ch, right_ch in symmetric_pairs:
                    results[f'{band_name}_{left_ch}_{right_ch}_symmetry'] = 0.0
        
        return results
