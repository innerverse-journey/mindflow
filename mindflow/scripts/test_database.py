"""
Test script to verify database functionality.
Creates a test session and stores some sample data.
"""

import numpy as np
from datetime import datetime, UTC
from mindflow.database import DatabaseManager
from mindflow.utils.data_generator import EEGStateGenerator
from mindflow.scripts.setup_database import setup_database

def test_database(db_path: str):
    """
    Test database functionality by creating a sample session.
    
    Args:
        db_path: Path to the database file
    """
    # Connect to database
    connection_string = f'sqlite:///{db_path}'
    db = DatabaseManager(connection_string)
    
    # Create test session
    device_info = {
        'device': 'muse2',
        'firmware': '1.0',
        'channels': ['TP9', 'AF7', 'AF8', 'TP10']
    }
    
    session = db.create_session('test_meditation', device_info)
    print(f"\nCreated test session with ID: {session.id}")
    
    # Generate some test data
    generator = EEGStateGenerator(duration=5)  # 5 seconds of data
    data = generator.generate_session([
        {'state': 'deep', 'duration': 5}
    ])
    
    # Store raw data
    db.store_raw_data(session.id, data, window_index=0, sampling_rate=256)
    print("Stored raw EEG data")
    
    # Store some metrics
    metrics = {
        'delta_power': 0.15,
        'theta_power': 0.35,
        'alpha_power': 0.25,
        'beta_power': 0.15,
        'gamma_power': 0.10,
        'meditation_score': 85.0,
        'focus_level': 75.0,
        'relaxation_level': 90.0
    }
    
    db.store_metrics(session.id, window_index=0, metrics=metrics)
    print("Stored processed metrics")
    
    # End session
    db.end_session(session.id, "Test meditation session completed successfully")
    print("Session ended")
    
    # Verify data
    raw_data = db.get_session_raw_data(session.id)
    metrics = db.get_session_metrics(session.id)
    summary = db.get_session_summary(session.id)
    
    print("\nData verification:")
    print(f"- Raw data windows: {len(raw_data)}")
    print(f"- Metrics windows: {len(metrics)}")
    print(f"- Session duration: {summary['session_info']['duration']:.2f} seconds")
    print(f"- Meditation score: {summary['metrics_summary']['avg_meditation_score']:.1f}")

if __name__ == '__main__':
    # Setup database and run test
    db_path = setup_database()
    test_database(db_path)
