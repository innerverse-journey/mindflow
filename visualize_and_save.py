import numpy as np
import brainflow
from brainflow.board_shim import BoardShim, BrainFlowInputParams, BoardIds
from brainflow.data_filter import DataFilter, FilterTypes, DetrendOperations
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from datetime import datetime
import uuid
from models import EEGReading
from db_config import get_db
from sqlalchemy.orm import Session

class MuseMonitor:
    def __init__(self):
        # Initialize parameters
        self.params = BrainFlowInputParams()
        self.params.mac_address = "00:55:DA:BB:7A:01"
        self.board_id = BoardIds.MUSE_S_BOARD.value
        
        # Initialize the board
        self.board = BoardShim(self.board_id, self.params)
        self.board.prepare_session()
        self.board.start_stream()
        
        # Get channel information
        self.eeg_channels = BoardShim.get_eeg_channels(self.board_id)
        self.sampling_rate = BoardShim.get_sampling_rate(self.board_id)
        
        # Generate a session ID
        self.session_id = str(uuid.uuid4())
        
        # Initialize database session
        self.db = next(get_db())
        
        # Initialize the plot
        self.fig, self.ax = plt.subplots(figsize=(12, 6))
        self.lines = []
        colors = ['b', 'g', 'r', 'c']
        self.channel_names = ['TP9', 'AF7', 'AF8', 'TP10']
        
        for i, color in enumerate(colors):
            line, = self.ax.plot([], [], color=color, label=self.channel_names[i])
            self.lines.append(line)
        
        self.ax.set_ylim(-500, 500)
        self.ax.set_xlim(0, 5)
        self.ax.legend()
        self.ax.grid(True)
        self.ax.set_title('Muse S EEG Data')
        self.ax.set_xlabel('Time (s)')
        self.ax.set_ylabel('Amplitude (μV)')

    def save_to_db(self, eeg_data):
        """Save the current EEG readings to the database."""
        reading = EEGReading(
            timestamp=datetime.utcnow(),
            channel_tp9=float(eeg_data[0][-1]),  # Get the latest reading
            channel_af7=float(eeg_data[1][-1]),
            channel_af8=float(eeg_data[2][-1]),
            channel_tp10=float(eeg_data[3][-1]),
            session_id=self.session_id
        )
        self.db.add(reading)
        self.db.commit()

    def update(self, frame):
        # Get the latest data
        data = self.board.get_current_board_data(self.sampling_rate)
        
        if data.size > 0:
            eeg_data = data[self.eeg_channels]
            
            # Save to database
            try:
                self.save_to_db(eeg_data)
            except Exception as e:
                print(f"Error saving to database: {e}")
            
            # Create time vector
            time_vector = np.linspace(0, 5, eeg_data.shape[1])
            
            # Update each line with new data
            for i, line in enumerate(self.lines):
                filtered_data = DataFilter.perform_bandpass(eeg_data[i], 
                                                         self.sampling_rate, 
                                                         2.0, 45.0, 4,
                                                         FilterTypes.BUTTERWORTH.value, 
                                                         0)
                line.set_data(time_vector, filtered_data)
        
        return self.lines

    def animate(self):
        ani = FuncAnimation(self.fig, self.update, interval=50, blit=True)
        plt.show()

    def close(self):
        self.board.stop_stream()
        self.board.release_session()
        self.db.close()

if __name__ == "__main__":
    try:
        monitor = MuseMonitor()
        monitor.animate()
    except KeyboardInterrupt:
        print("Stopping...")
    finally:
        if 'monitor' in locals():
            monitor.close()
            print("Session released.")
