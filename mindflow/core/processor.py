"""
Main EEG processing pipeline that combines all analysis modules.
"""

import numpy as np
from dataclasses import dataclass
from typing import Dict, Optional
import time

from mindflow.utils.preprocessing import EEGPreprocessor, PreprocessingParams
from mindflow.core.spectral import SpectralAnalyzer, SpectralParams
from mindflow.core.connectivity import ConnectivityAnalyzer, ConnectivityParams
from mindflow.core.complexity import ComplexityAnalyzer, ComplexityParams

@dataclass
class ProcessorParams:
    """Combined parameters for all processing modules."""
    preprocessing: Optional[PreprocessingParams] = None
    spectral: Optional[SpectralParams] = None
    connectivity: Optional[ConnectivityParams] = None
    complexity: Optional[ComplexityParams] = None
    
    def __post_init__(self):
        self.preprocessing = self.preprocessing or PreprocessingParams()
        self.spectral = self.spectral or SpectralParams()
        self.connectivity = self.connectivity or ConnectivityParams()
        self.complexity = self.complexity or ComplexityParams()

class EEGProcessor:
    """Main processing pipeline for EEG analysis."""
    
    def __init__(self, params: ProcessorParams = None):
        self.params = params or ProcessorParams()
        
        # Initialize all analyzers
        self.preprocessor = EEGPreprocessor(self.params.preprocessing)
        self.spectral = SpectralAnalyzer(self.params.spectral)
        self.connectivity = ConnectivityAnalyzer(self.params.connectivity)
        self.complexity = ComplexityAnalyzer(self.params.complexity)
        
        # Initialize state tracking
        self.processed_windows = 0
        self.last_process_time = None
        
    def process_window(self, data: np.ndarray, debug: bool = False) -> Dict:
        """
        Process a single window of EEG data.
        
        Args:
            data: EEG data of shape (n_channels, n_samples)
            debug: If True, print timing information
            
        Returns:
            Dictionary containing all computed metrics
        """
        start_time = time.time()
        
        # Preprocess data
        if debug:
            print("\nStarting preprocessing...")
        preproc_start = time.time()
        preproc_result = self.preprocessor.preprocess(data)
        cleaned_data = preproc_result['cleaned_data']
        if debug:
            print(f"Preprocessing done in {time.time() - preproc_start:.3f}s")
            print(f"Artifact ratio: {np.mean(preproc_result['artifact_mask']):.3%}")
        
        # Spectral analysis
        if debug:
            print("\nStarting spectral analysis...")
        spectral_start = time.time()
        spectral_result = self.spectral.analyze_window(cleaned_data)
        if debug:
            print(f"Spectral analysis done in {time.time() - spectral_start:.3f}s")
            for band, powers in spectral_result['relative_powers'].items():
                print(f"{band} relative power: {np.mean(powers):.3f}")
        
        # Connectivity analysis
        if debug:
            print("\nStarting connectivity analysis...")
        conn_start = time.time()
        connectivity_result = self.connectivity.analyze_window(cleaned_data)
        if debug:
            print(f"Connectivity analysis done in {time.time() - conn_start:.3f}s")
            print(f"Mean coherence: {np.mean([np.mean(v) for v in connectivity_result['coherence'].values()]):.3f}")
        
        # Complexity analysis
        if debug:
            print("\nStarting complexity analysis...")
        complex_start = time.time()
        complexity_result = self.complexity.analyze_window(cleaned_data)
        if debug:
            print(f"Complexity analysis done in {time.time() - complex_start:.3f}s")
            print(f"Mean sample entropy: {np.mean(complexity_result['sample_entropy']):.3f}")
        
        # Update state
        self.processed_windows += 1
        process_time = time.time() - start_time
        self.last_process_time = process_time
        
        if debug:
            print(f"\nTotal processing time: {process_time:.3f}s")
            
        return {
            'window_index': self.processed_windows,
            'process_time': process_time,
            'preprocessing': preproc_result,
            'spectral': spectral_result,
            'connectivity': connectivity_result,
            'complexity': complexity_result
        }
        
    def process_session(self, data: np.ndarray, debug: bool = False) -> Dict:
        """
        Process an entire session of EEG data.
        
        Args:
            data: EEG data of shape (n_channels, n_samples)
            debug: If True, print timing information
            
        Returns:
            List of dictionaries containing metrics for each window
        """
        # Get windows from preprocessor
        windows = self.preprocessor.get_windows(data)
        results = []
        
        if debug:
            print(f"\nProcessing {len(windows)} windows...")
            
        for i, window in enumerate(windows):
            if debug:
                print(f"\nProcessing window {i+1}/{len(windows)}")
            result = self.process_window(window, debug=debug)
            results.append(result)
            
        if debug:
            print(f"\nSession processing complete. Processed {len(results)} windows.")
            print(f"Average processing time per window: {np.mean([r['process_time'] for r in results]):.3f}s")
            
        return results
        
    def get_meditation_metrics(self, results: Dict) -> Dict:
        """
        Extract meditation-relevant metrics from processing results.
        
        Args:
            results: Processing results from process_window
            
        Returns:
            Dictionary of meditation-specific metrics
        """
        spectral = results['spectral']
        connectivity = results['connectivity']
        complexity = results['complexity']
        
        # Get relative band powers
        rel_powers = spectral['relative_powers']
        
        # Calculate meditation indicators
        theta_ratio = np.mean(rel_powers['theta']) / np.mean(rel_powers['beta'])
        front_back_coherence = np.mean([
            connectivity['coherence']['alpha'][0, 1],  # TP9-AF7
            connectivity['coherence']['alpha'][2, 3]   # AF8-TP10
        ])
        
        # Calculate overall meditation score (0-100)
        meditation_score = (
            40 * theta_ratio +                    # Strong theta indicates meditation
            30 * front_back_coherence +           # High coherence indicates stable state
            15 * (1 - np.mean(complexity['sample_entropy'])) +  # Lower entropy in deep meditation
            15 * (1 - np.mean(complexity['higuchi_fd']))      # Lower fractal dimension in meditation
        )
        
        meditation_score = max(0, min(100, meditation_score))
        
        return {
            'meditation_score': meditation_score,
            'theta_dominance': theta_ratio,
            'brain_coherence': front_back_coherence,
            'complexity_level': np.mean(complexity['sample_entropy']),
            'fractal_dimension': np.mean(complexity['higuchi_fd'])
        }
