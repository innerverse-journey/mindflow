"""Main script for running an EEG meditation session."""

import sys
import time
import logging
from typing import Dict, Any, Optional, Tuple
import numpy as np
from datetime import datetime
import pandas as pd
import os

from mindflow.database.manager import DatabaseManager
from mindflow.processing.signal_processor import SignalProcessor, ProcessingParams
from mindflow.processing.connectivity_analyzer import ConnectivityAnalyzer, ConnectivityParams
from mindflow.database.models import MeditationState

# Valid session types
VALID_SESSION_TYPES = ['meditation', 'focus', 'test']

class SessionManager:
    """Manages meditation session recording and analysis."""
    
    def __init__(self):
        """Initialize session manager."""
        connection_string = "sqlite:///mindflow.db"
        self.db = DatabaseManager(connection_string)
        self.signal_processor = SignalProcessor()
        self.connectivity_analyzer = ConnectivityAnalyzer()
        
        # Configure logging
        logging.basicConfig(
            level=logging.INFO,
            format='%(asctime)s - %(levelname)s - %(message)s'
        )
        self.logger = logging.getLogger(__name__)
    
    def start_session(self, session_type: str) -> str:
        """Start a new meditation session.
        
        Args:
            session_type: Type of session (meditation/focus/test)
            
        Returns:
            Session ID
        """
        if session_type not in VALID_SESSION_TYPES:
            raise ValueError(f"Invalid session type. Must be one of: {', '.join(VALID_SESSION_TYPES)}")
            
        # Create device info
        device_info = {
            'channels': ['AF7', 'AF8', 'TP9', 'TP10'],
            'sampling_rate': 256,
            'hardware': 'Test Device',
            'firmware': '1.0.0'
        }
        
        # Create session
        session_info = self.db.create_session(session_type, device_info)
        return session_info['id']
    
    def process_window(self, session_id: str, data: np.ndarray, window_index: int) -> Dict[str, Any]:
        """Process a window of EEG data.
        
        Args:
            session_id: Session ID
            data: Raw EEG data array (n_channels x n_samples)
            window_index: Window index
            
        Returns:
            Dictionary of computed metrics
        """
        # Store raw data
        self.db.store_raw_data(
            session_id=session_id,
            window_index=window_index,
            data=data.tolist(),
            sampling_rate=256.0
        )
        
        # Process basic metrics
        basic_metrics = self.signal_processor.process_window(data)
        self.db.store_eeg_metrics(session_id, basic_metrics)
        
        # Process advanced metrics
        advanced_metrics = {
            'coherence_metrics': self.connectivity_analyzer.compute_coherence(data, ['AF7', 'AF8', 'TP9', 'TP10']),
            'entropy_values': self.signal_processor.compute_entropy_measures(data),
            'fractal_measures': self.signal_processor.compute_fractal_measures(data),
            'state_classification': MeditationState.FOCUSED,  
            'confidence_score': 0.85
        }
        self.db.store_advanced_metrics(session_id, advanced_metrics)
        
        return {**basic_metrics, **advanced_metrics}
    
    def simulate_session(self, session_id: str, duration: int = 60):
        """Simulate an EEG session with synthetic data.
        
        Args:
            session_id: Session ID
            duration: Session duration in seconds
        """
        sampling_rate = 256
        window_size = 4  # seconds
        samples_per_window = window_size * sampling_rate
        n_channels = 4
        
        try:
            start_time = time.time()
            window_index = 0
            
            while time.time() - start_time < duration:
                # Generate synthetic EEG data (n_channels x n_samples)
                data = np.random.randn(n_channels, samples_per_window) * 10
                
                # Add simulated alpha waves (8-13 Hz)
                t = np.arange(samples_per_window) / sampling_rate
                alpha_freq = 10  # Hz
                alpha_wave = np.sin(2 * np.pi * alpha_freq * t) * 5
                
                # Add alpha wave to all channels
                for ch in range(n_channels):
                    data[ch, :] += alpha_wave
                
                # Process window
                metrics = self.process_window(session_id, data, window_index)
                
                # Log progress
                self.logger.info(f"Processed window {window_index}")
                self.logger.info(f"Alpha power: {metrics.get('alpha_power', 0):.2f}")
                self.logger.info(f"Meditation score: {metrics.get('meditation_score', 0):.2f}")
                
                window_index += 1
                time.sleep(1)  # Simulate real-time processing
                
        except KeyboardInterrupt:
            self.logger.info("\nSession interrupted by user")
        finally:
            # End session
            self.db.end_session(session_id)
            self.logger.info("Session ended")
            self.logger.info(f"Session ID: {session_id}")  # Show session ID at end
    
    def _get_dominant_band(self, metrics: Dict[str, float]) -> str:
        """Get dominant frequency band based on power values."""
        powers = {
            'Theta': metrics.get('theta_power', 0),
            'Alpha': metrics.get('alpha_power', 0),
            'Beta': metrics.get('beta_power', 0)
        }
        return max(powers.items(), key=lambda x: x[1])[0]
    
    def _get_level(self, value: Any) -> str:
        """Convert numerical or string value to Low/Moderate/High."""
        if value is None:
            return 'Low'
            
        # If already a string, capitalize first letter and return
        if isinstance(value, str):
            return value.capitalize()
            
        # Convert numerical value
        if value < 0.3:
            return 'Low'
        elif value < 0.7:
            return 'Moderate'
        return 'High'
    
    def export_session(self, session_id: str):
        """Export session data to Excel file.
        
        Args:
            session_id: Session ID to export
        """
        session_info = self.db.get_session(session_id)
        if not session_info:
            print(f"Session {session_id} not found")
            return
            
        metrics = self.db.get_session_metrics(session_id)
        if not metrics['eeg_metrics']:
            print("No metrics found for this session")
            return
            
        # Create output directory if it doesn't exist
        os.makedirs('exports', exist_ok=True)
        
        # Generate filename with timestamp
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        filename = f'exports/session_{session_id}_{timestamp}.xlsx'
        
        try:
            # Create summary data
            summary_data = []
            session_date = session_info['start_time'].strftime('%m/%d/%y')
            
            for metric in metrics['eeg_metrics']:
                # Calculate time since session start
                time_delta = metric['timestamp'] - session_info['start_time']
                timestamp = f"{int(time_delta.total_seconds() // 60):02d}:{int(time_delta.total_seconds() % 60):02d}"
                
                # Get dominant frequency band
                dominant_band = metric.get('dominant_frequency', '').capitalize()
                if not dominant_band:
                    dominant_band = self._get_dominant_band(metric)
                
                # Get variability and amplitude levels
                variability = self._get_level(metric.get('variability_level'))
                amplitude = self._get_level(metric.get('amplitude_level'))
                
                summary_data.append({
                    'Timestamp': timestamp,
                    'Dominant Frequency': dominant_band,
                    'Variability': variability,
                    'Amplitude': amplitude,
                    'Session Date': session_date
                })
            
            # Sort by timestamp
            summary_df = pd.DataFrame(summary_data)
            summary_df.sort_values('Timestamp', inplace=True)
            
            # Write to Excel
            with pd.ExcelWriter(filename, engine='openpyxl') as writer:
                summary_df.to_excel(writer, sheet_name='Summary', index=False)
            
            self.logger.info(f"Session data exported to {filename}")
            self.logger.info(f"Found {len(metrics['eeg_metrics'])} EEG metrics")
            self.logger.info(f"Found {len(metrics['advanced_metrics'])} advanced metrics")
            
        except Exception as e:
            self.logger.error(f"Error exporting session: {str(e)}")
            print(f"Error exporting session: {str(e)}")
            # Print additional debug info
            print(f"Number of EEG metrics: {len(metrics['eeg_metrics'])}")
            print(f"Number of advanced metrics: {len(metrics['advanced_metrics'])}")
            if metrics['eeg_metrics']:
                print("Sample EEG metric:", metrics['eeg_metrics'][0])

    def preview_export(self, session_id: str) -> pd.DataFrame:
        """Create and return the summary DataFrame that would be exported.
        
        Args:
            session_id: Session ID to preview
            
        Returns:
            DataFrame with the summary data
        """
        session_info = self.db.get_session(session_id)
        if not session_info:
            print(f"Session {session_id} not found")
            return None
            
        metrics = self.db.get_session_metrics(session_id)
        if not metrics['eeg_metrics']:
            print("No metrics found for this session")
            return None
            
        # Create summary data
        summary_data = []
        session_date = session_info['start_time'].strftime('%m/%d/%y')
        
        for metric in metrics['eeg_metrics']:
            # Calculate time since session start
            time_delta = metric['timestamp'] - session_info['start_time']
            timestamp = f"{int(time_delta.total_seconds() // 60):02d}:{int(time_delta.total_seconds() % 60):02d}"
            
            # Get dominant frequency band
            dominant_band = metric.get('dominant_frequency', '').capitalize()
            if not dominant_band:
                dominant_band = self._get_dominant_band(metric)
            
            # Get variability and amplitude levels
            variability = self._get_level(metric.get('variability_level'))
            amplitude = self._get_level(metric.get('amplitude_level'))
            
            summary_data.append({
                'Timestamp': timestamp,
                'Dominant Frequency': dominant_band,
                'Variability': variability,
                'Amplitude': amplitude,
                'Session Date': session_date
            })
        
        # Sort by timestamp
        summary_df = pd.DataFrame(summary_data)
        summary_df.sort_values('Timestamp', inplace=True)
        return summary_df

def main():
    """Main function."""
    manager = SessionManager()
    last_session_id = None
    
    while True:
        print("\n=== MindFlow Session Manager ===")
        print("1. Start New Session")
        print("2. Export Previous Session")
        print("3. Exit")
        
        try:
            choice = input("\nSelect option (1-3): ")
            
            if choice == "1":
                print("\n=== Starting New Session ===")
                session_type = input(f"Enter session type ({'/'.join(VALID_SESSION_TYPES)}) [meditation]: ")
                if not session_type:
                    session_type = "meditation"
                
                last_session_id = manager.start_session(session_type)
                print(f"\nStarting {session_type} session...")
                print("Press Ctrl+C to end the session")
                
                manager.simulate_session(last_session_id)
                
                # Prompt to export after session ends
                export = input("\nWould you like to export this session? (y/n): ")
                if export.lower() == 'y':
                    # Show preview
                    preview_df = manager.preview_export(last_session_id)
                    if preview_df is not None:
                        print("\nPreview of export data:")
                        print("\nFirst 5 rows:")
                        print(preview_df.head().to_string())
                        print("\nLast 5 rows:")
                        print(preview_df.tail().to_string())
                        
                        confirm = input("\nProceed with export? (y/n): ")
                        if confirm.lower() == 'y':
                            manager.export_session(last_session_id)
                
            elif choice == "2":
                if last_session_id:
                    print(f"\nLast session ID: {last_session_id}")
                session_id = input("Enter session ID (press Enter for last session): ")
                if not session_id and last_session_id:
                    session_id = last_session_id
                
                # Show preview
                preview_df = manager.preview_export(session_id)
                if preview_df is not None:
                    print("\nPreview of export data:")
                    print("\nFirst 5 rows:")
                    print(preview_df.head().to_string())
                    print("\nLast 5 rows:")
                    print(preview_df.tail().to_string())
                    
                    confirm = input("\nProceed with export? (y/n): ")
                    if confirm.lower() == 'y':
                        manager.export_session(session_id)
                
            elif choice == "3":
                print("\nExiting...")
                break
                
            else:
                print("\nInvalid choice. Please try again.")
                
        except KeyboardInterrupt:
            print("\nOperation cancelled by user")
        except Exception as e:
            print(f"\nError: {str(e)}")

if __name__ == "__main__":
    main()
