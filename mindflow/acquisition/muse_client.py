"""
MuseClient class for connecting to Muse EEG device using Brainflow
"""

import numpy as np
import time
from brainflow.board_shim import BoardShim, BrainFlowInputParams, BoardIds
from brainflow.data_filter import DataFilter

class MuseClient:
    def __init__(self, mac_address: str):
        self.params = BrainFlowInputParams()
        self.params.mac_address = mac_address  # Use MAC address for Bluetooth connection
        self.board_id = BoardIds.MUSE_S_BOARD.value  # Use MUSE_S_BOARD for Muse S
        self.board = BoardShim(self.board_id, self.params)
        self.data = None
        
        # Get the EEG channel indices for Muse S
        self.eeg_channels = BoardShim.get_eeg_channels(self.board_id)
        print(f"EEG channels: {self.eeg_channels}")
        
        # Get sampling rate
        self.sampling_rate = BoardShim.get_sampling_rate(self.board_id)
        print(f"Sampling rate: {self.sampling_rate}")

    def connect(self):
        """Connect to the Muse device."""
        BoardShim.enable_dev_board_logger()
        print("Preparing session...")
        self.board.prepare_session()
        print("Starting stream...")
        self.board.start_stream()
        print("Connected to Muse S and started streaming")
        time.sleep(2)  # Wait for the device to start streaming

    def start(self, callback):
        """Start streaming data and call the provided callback with the data."""
        try:
            last_data_count = 0
            while True:
                time.sleep(0.1)  # Add a small delay to prevent CPU overload
                
                # Get data from the board
                data = self.board.get_board_data()  # Get all data
                
                if data.size == 0:
                    print("No data received")
                    continue
                
                # Check if we have new data
                current_data_count = data.shape[1]
                if current_data_count <= last_data_count:
                    continue
                
                # Extract only the new data
                new_data = data[:, last_data_count:current_data_count]
                last_data_count = current_data_count
                
                # Extract only the EEG channels
                eeg_data = new_data[self.eeg_channels]
                
                # Print the shape of the data for debugging
                print(f"Raw data shape: {data.shape}, New data shape: {new_data.shape}, EEG data shape: {eeg_data.shape}")
                
                # Call the callback with the processed data
                callback(eeg_data)
        except KeyboardInterrupt:
            self.disconnect()
        finally:
            self.disconnect()

    def disconnect(self):
        """Disconnect from the Muse device."""
        print("Disconnecting from Muse S...")
        self.board.stop_stream()
        self.board.release_session()
        print("Disconnected from Muse S")