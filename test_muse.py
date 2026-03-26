"""
Simple test script to verify Muse data acquisition
"""

import time
import os
import numpy as np
from brainflow.board_shim import BoardShim, BrainFlowInputParams, BoardIds
from brainflow.data_filter import DataFilter

def main():
    # Enable debug output
    BoardShim.enable_dev_board_logger()
    
    # Set library path (try both possible locations)
    lib_path = "/usr/lib/libsimpleble-c.so"
    if not os.path.exists(lib_path):
        lib_path = "/usr/local/lib/libsimpleble-c.so"
    if os.path.exists(lib_path):
        os.environ['SIMPLEBLE_LIB_PATH'] = lib_path
    
    # Initialize board parameters
    params = BrainFlowInputParams()
    params.mac_address = "00:55:DA:BB:7A:01"  # Your Muse MAC address
    params.timeout = 15  # Increase timeout for connection
    board_id = BoardIds.MUSE_S_BOARD.value
    
    # Create board object
    board = BoardShim(board_id, params)
    
    try:
        # Start session
        print("Preparing session...")
        board.prepare_session()
        
        # Start stream
        print("Starting stream...")
        board.start_stream()
        
        # Wait for device to start
        time.sleep(2)
        
        # Get EEG channels for reference
        eeg_channels = BoardShim.get_eeg_channels(board_id)
        print(f"EEG channels: {eeg_channels}")
        
        # Get sampling rate
        sampling_rate = BoardShim.get_sampling_rate(board_id)
        print(f"Sampling rate: {sampling_rate} Hz")
        
        # Collect and print data for a few seconds
        for i in range(10):  # Run for 10 iterations
            time.sleep(0.5)  # Wait half a second between reads
            
            # Get data
            data = board.get_board_data()  # Get all data
            
            if data.size > 0:
                print(f"\nIteration {i+1}:")
                print(f"Data shape: {data.shape}")
                if len(eeg_channels) > 0:
                    eeg_data = data[eeg_channels]
                    print(f"EEG data shape: {eeg_data.shape}")
                    print(f"EEG data mean: {np.mean(eeg_data)}")
                    print(f"EEG data range: {np.min(eeg_data)} to {np.max(eeg_data)}")
            else:
                print(f"\nIteration {i+1}: No data received")
    
    except KeyboardInterrupt:
        print("\nStopping...")
    except Exception as e:
        print(f"\nError: {e}")
    finally:
        # Stop and release session
        print("\nCleaning up...")
        if board.is_prepared():
            board.stop_stream()
            board.release_session()
        print("Done.")

if __name__ == "__main__":
    main()
