"""
Real-time EEG processing pipeline
"""

import numpy as np
from typing import Dict, List, Callable
from dataclasses import dataclass
from queue import Queue, Empty
from threading import Thread, Event
import time

from ..analysis.spectral import SpectralAnalyzer, SpectralMetrics
from ..analysis.dmn import DMNAnalyzer, DMNMetrics
from ..analysis.artifacts import ArtifactDetector

@dataclass
class ProcessingConfig:
    """Configuration for the real-time processing pipeline"""
    sampling_rate: float = 256.0
    window_size: float = 4.0  # seconds
    overlap: float = 0.5      # overlap between windows (0-1)
    channel_map: Dict[str, int] = None
    artifact_methods: List[str] = None

@dataclass
class ProcessedData:
    """Container for processed EEG data and metrics"""
    timestamp: float
    raw_data: np.ndarray
    clean_data: np.ndarray
    spectral_metrics: SpectralMetrics
    dmn_metrics: DMNMetrics
    artifacts_mask: np.ndarray

class RealTimeProcessor:
    """Real-time EEG processing pipeline"""
    
    def __init__(self, config: ProcessingConfig):
        self.config = config
        self.window_samples = int(config.window_size * config.sampling_rate)
        self.overlap_samples = int(config.overlap * config.sampling_rate)
        self.step_samples = self.window_samples - self.overlap_samples
        
        # Initialize analyzers
        self.spectral = SpectralAnalyzer(config.sampling_rate, config.window_size)
        self.dmn = DMNAnalyzer(config.sampling_rate, config.window_size)
        self.artifact_detector = ArtifactDetector(config.sampling_rate)
        
        # Processing queue and thread
        self.data_queue = Queue()
        self.result_callbacks: List[Callable[[ProcessedData], None]] = []
        self.processing_thread = None
        self.stop_event = Event()
        
        # Buffer for continuous data
        self.num_channels = len(config.channel_map)
        self.data_buffer = np.zeros((self.num_channels, self.window_samples))
        self.buffer_count = 0
        
    def start(self):
        """Start the processing thread"""
        if self.processing_thread is not None and self.processing_thread.is_alive():
            return
            
        self.stop_event.clear()
        self.processing_thread = Thread(target=self._processing_loop)
        self.processing_thread.daemon = True
        self.processing_thread.start()
        
    def stop(self):
        """Stop the processing thread"""
        self.stop_event.set()
        if self.processing_thread is not None:
            self.processing_thread.join()
            
    def add_callback(self, callback: Callable[[ProcessedData], None]):
        """Add a callback for processed data"""
        self.result_callbacks.append(callback)
        
    def process_data(self, data: np.ndarray):
        """
        Add new data to the processing queue
        
        Args:
            data: EEG data chunk (channels x samples)
        """
        if data.size == 0:
            print("Received empty data")
            return
            
        print(f"Processing data shape: {data.shape}")
        
        # Ensure data is in the correct format (channels x samples)
        if len(data.shape) == 1:
            data = data.reshape(1, -1)
        elif data.shape[0] > data.shape[1]:
            data = data.T
            
        # Extract only the channels we need
        if data.shape[0] > self.num_channels:
            data = data[:self.num_channels]
            
        print(f"Formatted data shape: {data.shape}")
        
        self.data_queue.put((time.time(), data))
        
    def _processing_loop(self):
        """Main processing loop"""
        while not self.stop_event.is_set():
            try:
                # Get data from queue with timeout
                timestamp, data = self.data_queue.get(timeout=0.1)
                
                # Update buffer
                samples_to_add = data.shape[1]
                if samples_to_add == 0:
                    continue
                    
                if samples_to_add + self.buffer_count > self.window_samples:
                    # Buffer is full, shift data
                    shift = samples_to_add
                    self.data_buffer[:, :-shift] = self.data_buffer[:, shift:]
                    self.buffer_count = self.window_samples - shift
                    
                # Add new data
                self.data_buffer[:, self.buffer_count:self.buffer_count+samples_to_add] = data
                self.buffer_count += samples_to_add
                
                # Process when we have a full window
                if self.buffer_count >= self.window_samples:
                    processed = self._process_window(timestamp)
                    
                    # Call callbacks with results
                    for callback in self.result_callbacks:
                        callback(processed)
                    
                    # Reset buffer count
                    self.buffer_count = self.overlap_samples
                    
            except Empty:
                continue  # No data available, continue waiting
            except Exception as e:
                print(f"Error in processing loop: {e}")
                continue
                
    def _process_window(self, timestamp: float) -> ProcessedData:
        """Process a window of EEG data"""
        # Detect and remove artifacts
        artifacts_mask = self.artifact_detector.detect_artifacts(
            self.data_buffer,
            methods=self.config.artifact_methods
        )
        clean_data = self.artifact_detector.remove_artifacts(
            self.data_buffer,
            artifacts_mask,
            method='interpolate'
        )
        
        # Compute spectral metrics
        spectral_metrics = self.spectral.compute_all_metrics(
            clean_data,
            channel_pairs=[(i, j) for i in range(len(self.config.channel_map))
                          for j in range(i+1, len(self.config.channel_map))]
        )
        
        # Compute DMN metrics
        dmn_metrics = self.dmn.compute_dmn_metrics(
            clean_data,
            self.config.channel_map
        )
        
        return ProcessedData(
            timestamp=timestamp,
            raw_data=self.data_buffer.copy(),
            clean_data=clean_data,
            spectral_metrics=spectral_metrics,
            dmn_metrics=dmn_metrics,
            artifacts_mask=artifacts_mask
        )
