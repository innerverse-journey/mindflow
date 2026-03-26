"""Test suite for database functionality."""

import unittest
import numpy as np
from datetime import datetime, timedelta, timezone
import os
import tempfile
from typing import Tuple

from mindflow.database import DatabaseManager, Session, RawEEGData, ProcessedMetrics
from mindflow.utils.data_generator import EEGStateGenerator

class TestDatabase(unittest.TestCase):
    def setUp(self):
        """Set up test database and generate test data."""
        # Create temporary database
        self.temp_db = tempfile.NamedTemporaryFile(delete=False)
        self.db_path = self.temp_db.name
        self.connection_string = f'sqlite:///{self.db_path}'
        
        # Initialize database manager
        self.db = DatabaseManager(self.connection_string)
        
        # Generate test data
        self.generator = EEGStateGenerator(duration=10)
        self.test_data = self._generate_test_data()
        
        print("\nTest database initialized.")
        
    def tearDown(self):
        """Clean up temporary database."""
        self.temp_db.close()
        os.unlink(self.db_path)
        
    def _generate_test_data(self) -> Tuple[np.ndarray, dict]:
        """Generate test EEG data and metrics."""
        # Generate 10 seconds of deep meditation data
        data = self.generator.generate_session([
            {'state': 'deep', 'duration': 10}
        ])
        
        # Create sample metrics
        metrics = {
            'delta_power': 0.15,
            'theta_power': 0.35,
            'alpha_power': 0.25,
            'beta_power': 0.15,
            'gamma_power': 0.10,
            'dominant_frequency': 6.5,
            'spectral_entropy': 0.8,
            'coherence_theta': 0.7,
            'coherence_alpha': 0.6,
            'coherence_beta': 0.5,
            'phase_lag_index': 0.4,
            'brain_symmetry': 0.8,
            'sample_entropy': 1.5,
            'permutation_entropy': 0.9,
            'fractal_dimension': 1.6,
            'dfa_exponent': 0.7,
            'meditation_score': 85.0,
            'focus_level': 75.0,
            'relaxation_level': 90.0
        }
        
        return data, metrics
        
    def test_session_management(self):
        """Test creating and ending sessions."""
        print("\nTesting session management...")
        
        # Test creating session
        device_info = {'device': 'muse2', 'firmware': '1.0'}
        session = self.db.create_session('meditation', device_info)
        
        self.assertIsNotNone(session.id)
        self.assertEqual(session.session_type, 'meditation')
        self.assertEqual(session.device_info, device_info)
        
        # Test ending session
        notes = "Great meditation session"
        self.db.end_session(session.id, notes)
        
        with self.db.Session() as db_session:
            updated_session = db_session.get(Session, session.id)
            self.assertIsNotNone(updated_session.end_time)
            self.assertGreater(updated_session.duration, 0)
            self.assertEqual(updated_session.user_notes, notes)
        
        print("Session management tests passed.")
        
    def test_raw_data_storage(self):
        """Test storing and retrieving raw EEG data."""
        print("\nTesting raw data storage...")
        
        # Create session
        session = self.db.create_session('meditation')
        
        # Store multiple windows of data
        n_windows = 4
        window_size = len(self.test_data[0]) // n_windows
        
        for i in range(n_windows):
            start = i * window_size
            end = start + window_size
            window_data = self.test_data[0][:, start:end]
            self.db.store_raw_data(session.id, window_data, i, 256)
        
        # Retrieve data
        stored_data = self.db.get_session_raw_data(session.id)
        
        self.assertEqual(len(stored_data), n_windows)
        
        # Verify data integrity
        for i, (timestamp, data) in enumerate(stored_data):
            start = i * window_size
            end = start + window_size
            original = self.test_data[0][:, start:end]
            np.testing.assert_array_almost_equal(data, original)
        
        print("Raw data storage tests passed.")
        
    def test_metrics_storage(self):
        """Test storing and retrieving processed metrics."""
        print("\nTesting metrics storage...")
        
        # Create session
        session = self.db.create_session('meditation')
        
        # Store metrics for multiple windows
        n_windows = 4
        additional_metrics = {'custom_metric': 0.5}
        
        for i in range(n_windows):
            # Add some variation to metrics
            metrics = self.test_data[1].copy()
            metrics['meditation_score'] += np.random.normal(0, 5)
            self.db.store_metrics(session.id, i, metrics, additional_metrics)
        
        # Retrieve metrics
        stored_metrics = self.db.get_session_metrics(session.id)
        
        self.assertEqual(len(stored_metrics), n_windows)
        
        # Verify metric values
        for metrics in stored_metrics:
            self.assertIn('meditation_score', metrics)
            self.assertIn('spectral', metrics)
            self.assertIn('connectivity', metrics)
            self.assertIn('complexity', metrics)
            self.assertEqual(metrics['additional'], additional_metrics)
        
        print("Metrics storage tests passed.")
        
    def test_session_summary(self):
        """Test generating session summaries."""
        print("\nTesting session summary...")
        
        # Create session with multiple windows of data
        session = self.db.create_session('meditation')
        n_windows = 4
        
        # Store metrics with varying meditation scores
        scores = [70, 80, 90, 85]
        for i in range(n_windows):
            metrics = self.test_data[1].copy()
            metrics['meditation_score'] = scores[i]
            self.db.store_metrics(session.id, i, metrics)
        
        # End session
        self.db.end_session(session.id, "Test session")
        
        # Get summary
        summary = self.db.get_session_summary(session.id)
        
        # Verify summary statistics
        self.assertIn('session_info', summary)
        self.assertIn('metrics_summary', summary)
        
        metrics_summary = summary['metrics_summary']
        self.assertAlmostEqual(metrics_summary['avg_meditation_score'], np.mean(scores))
        self.assertAlmostEqual(metrics_summary['max_meditation_score'], max(scores))
        
if __name__ == '__main__':
    unittest.main()
