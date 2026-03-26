"""
Example script demonstrating real-time meditation monitoring
"""

import numpy as np
from mindflow.processing.realtime import RealTimeProcessor, ProcessingConfig
from mindflow.acquisition import MuseClient
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
import time
import threading
import queue
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import tkinter as tk

# Configure the processor
config = ProcessingConfig(
    sampling_rate=256,
    window_size=4.0,
    overlap=0.5,
    channel_map={
        'TP9': 0, 'AF7': 1,
        'AF8': 2, 'TP10': 3
    },
    artifact_methods=['amplitude', 'statistical']
)

class MeditationMonitor:
    def __init__(self):
        # Create main window
        self.root = tk.Tk()
        self.root.title("Meditation Monitor")
        self.root.protocol("WM_DELETE_WINDOW", self.on_closing)
        
        # Create processor
        self.processor = RealTimeProcessor(config)
        
        # Create figure and canvas
        self.fig, self.axes = plt.subplots(2, 2, figsize=(15, 10))
        self.canvas = FigureCanvasTkAgg(self.fig, master=self.root)
        self.canvas.draw()
        self.canvas.get_tk_widget().pack(side=tk.TOP, fill=tk.BOTH, expand=1)
        
        # Initialize plots
        self.times = np.linspace(0, 60, 300)  # 1 minute of history
        self.focus_history = np.zeros_like(self.times)
        self.dmn_history = np.zeros_like(self.times)
        self.band_powers = {band: np.zeros_like(self.times) 
                          for band in ['theta', 'alpha', 'beta', 'gamma']}
        
        # Setup subplots
        self.focus_line, = self.axes[0,0].plot(self.times, self.focus_history)
        self.axes[0,0].set_title('Focus Score')
        self.axes[0,0].set_ylim(0, 1)
        
        self.dmn_line, = self.axes[0,1].plot(self.times, self.dmn_history)
        self.axes[0,1].set_title('DMN Activity')
        self.axes[0,1].set_ylim(0, 1)
        
        # Band powers plot
        self.band_lines = {}
        for band in self.band_powers:
            line, = self.axes[1,0].plot(self.times, self.band_powers[band], 
                                      label=band.capitalize())
            self.band_lines[band] = line
        self.axes[1,0].set_title('Band Powers')
        self.axes[1,0].legend()
        
        # Raw EEG plot
        self.eeg_times = np.linspace(0, 4, 1000)  # 4 seconds of data
        self.eeg_data = np.zeros((4, 1000))  # 4 seconds of data at 256 Hz
        self.eeg_lines = []
        for i in range(4):
            line, = self.axes[1,1].plot(self.eeg_times, np.zeros(1000))
            self.eeg_lines.append(line)
        self.axes[1,1].set_title('Raw EEG')
        self.axes[1,1].set_ylim(-100, 100)
        self.axes[1,1].set_xlabel('Time (s)')
        self.axes[1,1].set_ylabel('Amplitude (µV)')
        
        # Add callback for processed data
        self.processor.add_callback(self.update_plots)
        
        # Flag for running
        self.running = True
        
        # Queue for plot updates
        self.plot_queue = queue.Queue()
        
        # Adjust layout
        plt.tight_layout()
        
    def update_plots(self, data):
        """Queue the data for plotting"""
        if not self.running:
            return
        self.plot_queue.put(data)
        
    def _update_plot_data(self, data):
        """Update the plot data"""
        try:
            # Update raw EEG plot
            if data.shape[1] > 0:
                for i in range(min(4, data.shape[0])):
                    self.eeg_data[i] = np.roll(self.eeg_data[i], -data.shape[1])
                    self.eeg_data[i, -data.shape[1]:] = data[i]
                    self.eeg_lines[i].set_ydata(self.eeg_data[i])
            else:
                print("No data to update plots.")  
            # Update other plots with mock data for now
            self.focus_history = np.roll(self.focus_history, -1)
            self.focus_history[-1] = np.random.random()
            
            self.dmn_history = np.roll(self.dmn_history, -1)
            self.dmn_history[-1] = np.random.random()
            
            for band in self.band_powers:
                self.band_powers[band] = np.roll(self.band_powers[band], -1)
                self.band_powers[band][-1] = np.random.random()
            
            # Update plot data
            self.focus_line.set_ydata(self.focus_history)
            self.dmn_line.set_ydata(self.dmn_history)
            
            for band, line in self.band_lines.items():
                line.set_ydata(self.band_powers[band])
            
            # Redraw
            self.canvas.draw_idle()
            
        except Exception as e:
            print(f"Error updating plots: {e}")
        
    def _animation_loop(self):
        """Animation function for updating plots"""
        if not self.running:
            return
            
        try:
            # Get all available data from queue
            while not self.plot_queue.empty():
                data = self.plot_queue.get_nowait()
                self._update_plot_data(data)
        except queue.Empty:
            pass
        
        # Schedule next update
        if self.running:
            self.root.after(50, self._animation_loop)
        
    def on_closing(self):
        """Handle window closing"""
        self.stop()
        self.root.quit()
        self.root.destroy()
        
    def start(self):
        """Start the monitoring session"""
        # Start the processor
        self.processor.start()
        
        # Start animation loop
        self._animation_loop()
        
        # Start Tkinter main loop
        self.root.mainloop()
        
    def stop(self):
        """Stop the monitoring session"""
        self.running = False
        self.processor.stop()
        plt.close('all')

def main():
    # Create and start the monitor
    monitor = MeditationMonitor()
    
    # Connect to Muse
    muse = MuseClient("00:55:DA:BB:7A:01")
    muse.connect()
    
    try:
        # Start streaming in a separate thread
        stream_thread = threading.Thread(target=lambda: muse.start(monitor.processor.process_data))
        stream_thread.daemon = True
        stream_thread.start()
        
        # Start monitoring (this will block until window is closed)
        monitor.start()
    except KeyboardInterrupt:
        print("\nStopping meditation monitor...")
    finally:
        monitor.stop()

if __name__ == "__main__":
    main()
