"""
Generate synthetic EEG data that mimics Muse S headband output for testing purposes.
"""

import numpy as np
from typing import Dict, Tuple, List
import json
import os

class EEGStateGenerator:
    def __init__(self, sampling_rate: int = 256, duration: int = 300):
        """
        Initialize the EEG state generator.
        
        Args:
            sampling_rate: Number of samples per second (default: 256 Hz)
            duration: Duration of the session in seconds (default: 300s = 5min)
        """
        self.sampling_rate = sampling_rate
        self.duration = duration
        self.num_samples = sampling_rate * duration
        self.time = np.linspace(0, duration, self.num_samples)
        
        # Frequency bands
        self.bands = {
            'delta': (0.5, 4),
            'theta': (4, 8),
            'alpha': (8, 12),
            'beta': (12, 30),
            'gamma': (30, 100)
        }
        
        # Meditation states with their characteristics
        self.states = {
            'deep': {
                'dominant': 'theta',
                'amplitude': 15,
                'variability': 0.2,
                'noise_level': 0.1
            },
            'focused': {
                'dominant': 'alpha',
                'amplitude': 12,
                'variability': 0.3,
                'noise_level': 0.15
            },
            'transitional': {
                'dominant': ['theta', 'alpha'],
                'amplitude': 10,
                'variability': 0.4,
                'noise_level': 0.2
            }
        }

    def generate_band_signal(self, band: str, amplitude: float, 
                           variability: float, num_samples: int) -> np.ndarray:
        """Generate signal for a specific frequency band."""
        fmin, fmax = self.bands[band]
        frequencies = np.linspace(fmin, fmax, int(fmax - fmin + 1))
        time = np.linspace(0, num_samples/self.sampling_rate, num_samples)
        signal = np.zeros(num_samples)
        
        for freq in frequencies:
            # Add some random phase
            phase = np.random.rand() * 2 * np.pi
            # Add some amplitude variability
            amp = amplitude * (1 + np.random.normal(0, variability, num_samples))
            signal += amp * np.sin(2 * np.pi * freq * time + phase)
            
        return signal

    def generate_meditation_state(self, state: str, 
                                duration_samples: int) -> np.ndarray:
        """Generate EEG signal for a specific meditation state."""
        state_params = self.states[state]
        signal = np.zeros(duration_samples)
        
        # Generate dominant frequency band(s)
        if isinstance(state_params['dominant'], list):
            # For transitional states, mix multiple bands
            for band in state_params['dominant']:
                signal += self.generate_band_signal(
                    band,
                    state_params['amplitude'],
                    state_params['variability'],
                    duration_samples
                )
        else:
            # For stable states, use single dominant band
            signal += self.generate_band_signal(
                state_params['dominant'],
                state_params['amplitude'],
                state_params['variability'],
                duration_samples
            )
            
        # Add other bands at lower amplitudes
        for band in self.bands:
            if band != state_params['dominant']:
                signal += 0.3 * self.generate_band_signal(
                    band,
                    state_params['amplitude'],
                    state_params['variability'],
                    duration_samples
                )
                
        # Add noise
        noise = np.random.normal(
            0,
            state_params['noise_level'] * state_params['amplitude'],
            duration_samples
        )
        signal += noise
        
        return signal

    def generate_session(self, sequence: List[Dict[str, int]] = None) -> np.ndarray:
        """
        Generate a full meditation session with multiple states.
        
        Args:
            sequence: List of dicts with 'state' and 'duration' (in seconds)
                     If None, generates a default sequence
        
        Returns:
            numpy.ndarray of shape (4, num_samples) representing the 4 EEG channels
        """
        if sequence is None:
            sequence = [
                {'state': 'focused', 'duration': 60},
                {'state': 'transitional', 'duration': 30},
                {'state': 'deep', 'duration': 120},
                {'state': 'transitional', 'duration': 30},
                {'state': 'focused', 'duration': 60}
            ]
            
        # Initialize empty signal array for 4 channels
        full_signal = np.zeros((4, self.num_samples))
        current_sample = 0
        
        for state_info in sequence:
            state = state_info['state']
            duration = state_info['duration']
            samples = duration * self.sampling_rate
            
            if current_sample + samples > self.num_samples:
                samples = self.num_samples - current_sample
                
            # Generate slightly different signals for each channel
            for channel in range(4):
                channel_signal = self.generate_meditation_state(state, samples)
                # Add channel-specific characteristics
                if channel < 2:  # Front channels (AF7, AF8)
                    channel_signal *= 1.2  # Slightly stronger signal in front
                full_signal[channel, current_sample:current_sample + samples] = channel_signal
                
            current_sample += samples
            
        return full_signal

    def save_session(self, filename: str, data: np.ndarray = None):
        """Save generated session to a file."""
        if data is None:
            data = self.generate_session()
            
        np.save(filename, data)
        
        # Save metadata
        metadata = {
            'sampling_rate': self.sampling_rate,
            'duration': self.duration,
            'channels': ['TP9', 'AF7', 'AF8', 'TP10'],
            'bands': self.bands,
            'states': self.states
        }
        
        metadata_file = filename.replace('.npy', '_metadata.json')
        with open(metadata_file, 'w') as f:
            json.dump(metadata, f, indent=4)

def generate_test_data(output_dir: str):
    """Generate a set of test data files."""
    generator = EEGStateGenerator()
    
    # Create different meditation sequences
    sequences = {
        'beginner': [
            {'state': 'focused', 'duration': 60},
            {'state': 'transitional', 'duration': 30},
            {'state': 'focused', 'duration': 90},
            {'state': 'transitional', 'duration': 30},
            {'state': 'deep', 'duration': 90}
        ],
        'advanced': [
            {'state': 'focused', 'duration': 30},
            {'state': 'deep', 'duration': 180},
            {'state': 'transitional', 'duration': 30},
            {'state': 'focused', 'duration': 60}
        ],
        'variable': [
            {'state': 'focused', 'duration': 45},
            {'state': 'transitional', 'duration': 45},
            {'state': 'deep', 'duration': 90},
            {'state': 'transitional', 'duration': 45},
            {'state': 'focused', 'duration': 75}
        ]
    }
    
    os.makedirs(output_dir, exist_ok=True)
    
    for name, sequence in sequences.items():
        data = generator.generate_session(sequence)
        filename = os.path.join(output_dir, f'meditation_{name}.npy')
        generator.save_session(filename, data)
        
if __name__ == '__main__':
    # Generate test data
    test_data_dir = '../tests/test_data'
    generate_test_data(test_data_dir)
