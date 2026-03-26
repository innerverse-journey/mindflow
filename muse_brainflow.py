import argparse
import time
import numpy as np
import brainflow
from brainflow.board_shim import BoardShim, BrainFlowInputParams, BoardIds
from brainflow.data_filter import DataFilter, FilterTypes, DetrendOperations

def main():
    BoardShim.enable_dev_board_logger()

    # Initialize board parameters
    params = BrainFlowInputParams()
    # Set the MAC address of your Muse device
    params.mac_address = "00:55:DA:BB:7A:01"
    
    # Muse S board ID (since you have a Muse S)
    board_id = BoardIds.MUSE_S_BOARD.value
    
    try:
        print("Attempting to connect to Muse S...")
        board = BoardShim(board_id, params)
        
        print("Preparing session...")
        board.prepare_session()
        
        print("Starting stream...")
        board.start_stream()
        
        print("Successfully connected! Starting data collection. Press Ctrl+C to stop.")
        
        while True:
            time.sleep(1)
            
            # Get board data
            data = board.get_current_board_data(256)  # Get 256 samples
            
            if data.size > 0:
                # Print some basic stats about the EEG channels
                eeg_channels = BoardShim.get_eeg_channels(board_id)
                eeg_data = data[eeg_channels]
                
                print(f"Number of EEG channels: {len(eeg_channels)}")
                print(f"Average values across channels: {np.mean(eeg_data, axis=1)}")
                print("---")
            
    except KeyboardInterrupt:
        print("\nStopping data collection...")
    except Exception as e:
        print(f"Error occurred: {e}")
    finally:
        if 'board' in locals() and board.is_prepared():
            board.stop_stream()
            board.release_session()
            print("Session released.")

if __name__ == "__main__":
    main()
