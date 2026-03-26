"""
Test the EEG data generator functionality.
"""

import unittest
import numpy as np
import os
import json
import sys
from pathlib import Path

# Add parent directory to path to import from utils
sys.path.append(str(Path(__file__).parent.parent))
from utils.data_generator import EEGStateGenerator, generate_test_data

class TestEEGDataGenerator(unittest.TestCase):
    def setUp(self):
        self.generator = EEGStateGenerator(sampling_rate=256, duration=300)
        self.test_dir = Path(__file__).parent / 'test_data'
        self.test_dir.mkdir(exist_ok=True)

    def test_signal_properties(self):
        """Test basic properties of generated signals."""
        print("\nTesting signal properties...")
        data = self.generator.generate_session()
        
        # Check shape (4 channels, sampling_rate * duration samples)
        print(f"Data shape: {data.shape}")
        print(f"Max amplitude: {np.abs(data).max():.2f}")
        print(f"Mean amplitude: {np.abs(data).mean():.2f}")
        print(f"Standard deviation: {np.std(data):.2f}")
        
        self.assertEqual(data.shape, (4, 256 * 300))
        self.assertTrue(np.abs(data).max() < 200)
        self.assertTrue(np.abs(data).mean() < 50)

    def test_state_characteristics(self):
        """Test if different states have expected frequency characteristics."""
        print("\nTesting state characteristics...")
        duration = 10
        samples = duration * self.generator.sampling_rate
        generator = EEGStateGenerator(sampling_rate=256, duration=duration)
        
        states = ['deep', 'focused', 'transitional']
        for state in states:
            print(f"\nTesting {state} state:")
            sequence = [{'state': state, 'duration': duration}]
            data = generator.generate_session(sequence)
            
            # Compute power spectrum
            for channel in range(4):
                freqs, psd = np.fft.rfftfreq(samples, 1/256), np.abs(np.fft.rfft(data[channel]))
                
                theta_power = np.mean(psd[(freqs >= 4) & (freqs <= 8)])
                alpha_power = np.mean(psd[(freqs >= 8) & (freqs <= 12)])
                
                print(f"Channel {channel}:")
                print(f"  Theta power: {theta_power:.2f}")
                print(f"  Alpha power: {alpha_power:.2f}")
                print(f"  Ratio (theta/alpha): {theta_power/alpha_power:.2f}")
                
                if state == 'deep':
                    self.assertGreater(theta_power, alpha_power)
                elif state == 'focused':
                    self.assertGreater(alpha_power, theta_power)

    def test_file_generation(self):
        """Test if files are generated correctly."""
        print("\nTesting file generation...")
        generate_test_data(str(self.test_dir))
        
        # Check if files exist
        for state in ['beginner', 'advanced', 'variable']:
            data_file = self.test_dir / f'meditation_{state}.npy'
            metadata_file = self.test_dir / f'meditation_{state}_metadata.json'
            
            print(f"\nChecking {state} meditation files:")
            print(f"Data file exists: {data_file.exists()}")
            print(f"Metadata file exists: {metadata_file.exists()}")
            
            # Load and check data
            data = np.load(data_file)
            print(f"Data shape: {data.shape}")
            print(f"Data range: [{np.min(data):.2f}, {np.max(data):.2f}]")
            
            self.assertEqual(len(data.shape), 2)
            self.assertEqual(data.shape[0], 4)
            
            # Check metadata
            with open(metadata_file) as f:
                metadata = json.load(f)
            print(f"Sampling rate: {metadata['sampling_rate']}")
            print(f"Number of channels: {len(metadata['channels'])}")
            
            self.assertEqual(metadata['sampling_rate'], 256)
            self.assertEqual(len(metadata['channels']), 4)

if __name__ == '__main__':
    unittest.main()
