"""
Test suite for EEG processing modules.
"""

import unittest
import numpy as np
import sys
from pathlib import Path

# Add parent directory to path
sys.path.append(str(Path(__file__).parent.parent.parent))

from mindflow.utils.data_generator import EEGStateGenerator
from mindflow.utils.preprocessing import EEGPreprocessor, PreprocessingParams
from mindflow.core.spectral import SpectralAnalyzer, SpectralParams
from mindflow.core.connectivity import ConnectivityAnalyzer, ConnectivityParams
from mindflow.core.complexity import ComplexityAnalyzer, ComplexityParams
from mindflow.core.processor import EEGProcessor, ProcessorParams

class TestEEGProcessing(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        """Set up test data once for all tests."""
        print("\nGenerating test data...")
        cls.generator = EEGStateGenerator(duration=10)  # 10 seconds of data
        
        # Generate different meditation states
        cls.deep_data = cls.generator.generate_session([
            {'state': 'deep', 'duration': 10}
        ])
        cls.focused_data = cls.generator.generate_session([
            {'state': 'focused', 'duration': 10}
        ])
        cls.transitional_data = cls.generator.generate_session([
            {'state': 'transitional', 'duration': 10}
        ])
        
        print("Test data generated.")
        
    def test_preprocessing(self):
        """Test preprocessing module."""
        print("\nTesting preprocessing module...")
        preprocessor = EEGPreprocessor()
        
        # Test with deep meditation data
        result = preprocessor.preprocess(self.deep_data)
        
        print(f"Input data shape: {self.deep_data.shape}")
        print(f"Cleaned data shape: {result['cleaned_data'].shape}")
        print(f"Number of windows: {len(result['windows'])}")
        print(f"Artifact ratio: {np.mean(result['artifact_mask']):.3%}")
        
        # Basic assertions
        self.assertEqual(result['cleaned_data'].shape, self.deep_data.shape)
        self.assertGreater(len(result['windows']), 0)
        
    def test_spectral_analysis(self):
        """Test spectral analysis module."""
        print("\nTesting spectral analysis module...")
        analyzer = SpectralAnalyzer()
        
        # Test with different meditation states
        for state, data in [
            ('deep', self.deep_data),
            ('focused', self.focused_data),
            ('transitional', self.transitional_data)
        ]:
            print(f"\nAnalyzing {state} meditation state:")
            result = analyzer.analyze_window(data)
            
            # Print relative powers
            for band, powers in result['relative_powers'].items():
                print(f"{band} relative power: {np.mean(powers):.3f}")
            
            dom_freqs, dom_amps = result['dominant_frequency']
            print(f"Dominant frequencies: {np.mean(dom_freqs):.1f} Hz")
            print(f"Spectral entropy: {np.mean(result['spectral_entropy']):.3f}")
            
            # State-specific assertions
            if state == 'deep':
                # Should have strong theta
                self.assertGreater(
                    np.mean(result['relative_powers']['theta']),
                    np.mean(result['relative_powers']['beta'])
                )
            elif state == 'focused':
                # Should have strong alpha
                self.assertGreater(
                    np.mean(result['relative_powers']['alpha']),
                    np.mean(result['relative_powers']['theta'])
                )
                
    def test_connectivity_analysis(self):
        """Test connectivity analysis module."""
        print("\nTesting connectivity analysis module...")
        analyzer = ConnectivityAnalyzer()
        
        # Test with deep meditation data
        result = analyzer.analyze_window(self.deep_data)
        
        print("\nCoherence values:")
        for band, matrix in result['coherence'].items():
            print(f"{band}: {np.mean(matrix):.3f}")
            
        print("\nSymmetry measures:")
        for key, value in result['symmetry'].items():
            print(f"{key}:")
            print(f"  Correlation: {value['correlation']:.3f}")
            print(f"  Amplitude difference: {value['amplitude_difference']:.3f}")
            
        # Basic assertions
        self.assertTrue(all(0 <= np.mean(m) <= 1 for m in result['coherence'].values()))
        
    def test_complexity_analysis(self):
        """Test complexity analysis module."""
        print("\nTesting complexity analysis module...")
        analyzer = ComplexityAnalyzer()
        
        # Test with different meditation states
        for state, data in [
            ('deep', self.deep_data),
            ('focused', self.focused_data)
        ]:
            print(f"\nAnalyzing {state} meditation state:")
            result = analyzer.analyze_window(data)
            
            print(f"Sample Entropy: {np.mean(result['sample_entropy']):.3f}")
            print(f"Permutation Entropy: {np.mean(result['permutation_entropy']):.3f}")
            print(f"Higuchi FD: {np.mean(result['higuchi_fd']):.3f}")
            print(f"DFA: {np.mean(result['dfa']):.3f}")
            print(f"LZC: {np.mean(result['lzc']):.3f}")
            
            # Complexity should be lower in deep meditation
            if state == 'deep':
                self.assertLess(
                    np.mean(result['sample_entropy']),
                    2.0  # Typical threshold for deep meditation
                )
                
    def test_full_pipeline(self):
        """Test the complete processing pipeline."""
        print("\nTesting complete processing pipeline...")
        processor = EEGProcessor()
        
        # Process different meditation states
        for state, data in [
            ('deep', self.deep_data),
            ('focused', self.focused_data),
            ('transitional', self.transitional_data)
        ]:
            print(f"\nProcessing {state} meditation state:")
            result = processor.process_window(data, debug=True)
            
            # Get meditation metrics
            metrics = processor.get_meditation_metrics(result)
            print("\nMeditation metrics:")
            for key, value in metrics.items():
                print(f"{key}: {value:.3f}")
                
            # State-specific assertions
            if state == 'deep':
                self.assertGreater(metrics['meditation_score'], 50)
                self.assertGreater(metrics['theta_dominance'], 1.0)
            elif state == 'focused':
                self.assertGreater(metrics['brain_coherence'], 0.3)
                
if __name__ == '__main__':
    unittest.main()
