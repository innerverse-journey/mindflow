import numpy as np
import brainflow
from brainflow.board_shim import BoardShim, BrainFlowInputParams, BoardIds
from brainflow.data_filter import DataFilter, FilterTypes, DetrendOperations
import matplotlib
matplotlib.use('TkAgg')
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

class MuseMonitor:
    def __init__(self):
        # Enable debug mode in BoardShim
        BoardShim.enable_dev_board_logger()

        # Initialize parameters
        self.params = BrainFlowInputParams()
        self.params.mac_address = "00:55:DA:BB:7A:01"
        self.board_id = BoardIds.MUSE_S_BOARD.value
        
        # Initialize the board
        self.board = BoardShim(self.board_id, self.params)
        print("Preparing session...")
        self.board.prepare_session()
        print("Starting stream...")
        self.board.start_stream()
        
        # Get channel information
        self.eeg_channels = BoardShim.get_eeg_channels(self.board_id)
        self.sampling_rate = BoardShim.get_sampling_rate(self.board_id)
        print(f"EEG Channels: {self.eeg_channels}")
        print(f"Sampling Rate: {self.sampling_rate}")
        
        # Initialize the plot
        self.fig, self.ax = plt.subplots(figsize=(12, 6))
        self.lines = []
        colors = ['b', 'g', 'r', 'c']
        channel_names = ['TP9', 'AF7', 'AF8', 'TP10']
        
        for i, color in enumerate(colors):
            line, = self.ax.plot([], [], color=color, label=channel_names[i])
            self.lines.append(line)
        
        self.ax.set_ylim(-1000, 1000)  # Adjusted for raw data range
        self.ax.set_xlim(0, 5)
        self.ax.legend()
        self.ax.grid(True)
        self.ax.set_title('Muse S EEG Data')
        self.ax.set_xlabel('Time (s)')
        self.ax.set_ylabel('Amplitude (μV)')
        
        # Store animation object as instance variable
        self.ani = None
        
        # Connect close event
        self.fig.canvas.mpl_connect('close_event', self.on_close)

    def update(self, frame):
        if not hasattr(self, 'board') or not self.board.is_prepared():
            return self.lines
            
        try:
            # Get the latest data
            data = self.board.get_current_board_data(self.sampling_rate)
            
            if data.size > 0:
                eeg_data = data[self.eeg_channels]
                
                # Print data shape and some values for debugging
                print(f"Data shape: {eeg_data.shape}")
                if eeg_data.size > 0:
                    print(f"Sample values: {eeg_data[0, :5]}")
                
                # Create time vector
                time_vector = np.linspace(0, 5, eeg_data.shape[1])
                
                # Update each line with new data
                for i, line in enumerate(self.lines):
                    if i < eeg_data.shape[0]:
                        try:
                            # Make a copy of the data for filtering
                            filtered_data = eeg_data[i].astype(np.float64)
                            
                            # Apply filtering in-place
                            DataFilter.perform_bandpass(filtered_data, 
                                                     self.sampling_rate,
                                                     2.0, 45.0, 4,
                                                     FilterTypes.BUTTERWORTH.value,
                                                     0)
                            
                            print(f"Channel {i} data shape: {filtered_data.shape}")
                            if filtered_data.size > 0:
                                print(f"Channel {i} values: {filtered_data[:5]}")
                            
                            # Update plot data
                            line.set_data(time_vector, filtered_data)
                            
                        except Exception as e:
                            print(f"Error processing channel {i}: {e}")
        except Exception as e:
            print(f"Error in update: {e}")
        
        return self.lines

    def animate(self):
        self.ani = FuncAnimation(self.fig, self.update, interval=100,
                               blit=True, cache_frame_data=False)
        plt.show()

    def on_close(self, event):
        print("Window closing, cleaning up...")
        self.close()

    def close(self):
        print("Closing session...")
        if hasattr(self, 'ani') and self.ani is not None:
            self.ani.event_source.stop()
        if hasattr(self, 'board') and self.board.is_prepared():
            self.board.stop_stream()
            self.board.release_session()
        plt.close('all')

if __name__ == "__main__":
    monitor = MuseMonitor()
    try:
        monitor.animate()
    except KeyboardInterrupt:
        print("\nStopping...")
    finally:
        monitor.close()
