# MindFlow - Advanced EEG Analysis System

This project provides a comprehensive suite of tools for real-time EEG analysis, with a focus on meditation and Default Mode Network (DMN) activity monitoring using the Muse S EEG headband.

## Features

### Real-Time Analysis
- **Frequency Band Analysis**: Monitor brain activity across Delta, Theta, Alpha, Beta, and Gamma bands
- **DMN Activity Tracking**: Real-time monitoring of Default Mode Network activity
- **Artifact Detection**: Advanced artifact detection and removal using multiple methods
- **Focus Score**: Real-time calculation of meditation focus based on EEG patterns

### Advanced Metrics
- **Spectral Analysis**
  - Band power calculations
  - Cross-frequency coupling
  - Coherence analysis between electrode pairs
  
- **DMN Analysis**
  - Alpha/Theta ratio tracking
  - Frontal-parietal coherence
  - Network synchronization
  - Temporal stability metrics

- **Quality Metrics**
  - Signal quality indicators
  - Artifact detection and removal
  - Baseline comparison

## Setup
1. Navigate to the project directory:
```bash
cd /home/levi/CascadeProjects/python_project
```

2. Create and activate the virtual environment:
```bash
python -m venv venv
source venv/bin/activate
```

3. Install dependencies:
```bash
pip install -r requirements.txt
```

## Project Structure

```
mindflow/
├── acquisition/        # Data acquisition from Muse
├── analysis/          # Core analysis modules
│   ├── spectral.py    # Frequency analysis
│   ├── dmn.py         # DMN analysis
│   └── artifacts.py   # Artifact detection
├── processing/        # Real-time processing
│   └── realtime.py    # Real-time pipeline
└── web/              # Web interface
    └── app.py        # FastAPI application
```

## Usage Examples

### 1. Basic Real-Time Processing

```python
from mindflow.processing.realtime import RealTimeProcessor, ProcessingConfig
from mindflow.acquisition import MuseClient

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

# Create processor
processor = RealTimeProcessor(config)

# Add callback for processed data
def on_data_processed(processed_data):
    print(f"Focus Score: {processed_data.dmn_metrics.focus_score:.2f}")
    print(f"DMN Activity: {processed_data.dmn_metrics.dmn_activity_score:.2f}")

processor.add_callback(on_data_processed)

# Start processing
processor.start()

# Connect to Muse and start streaming
# (Use your Muse's MAC address)
muse = MuseClient("00:55:DA:BB:7A:01")
muse.connect()
muse.start(processor.process_data)
```

### 2. Baseline Collection

```python
# Collect baseline data
baseline_data = collect_baseline_data(duration=60)  # 60 seconds

# Set baseline for DMN analysis
dmn_analyzer = DMNAnalyzer()
dmn_analyzer.set_baseline(baseline_data, channel_map)

# Now you can compare meditation sessions to baseline
meditation_metrics = dmn_analyzer.compute_dmn_metrics(meditation_data)
changes = dmn_analyzer.compare_to_baseline(meditation_metrics)
```

### 3. Advanced Analysis

```python
from mindflow.analysis.spectral import SpectralAnalyzer
from mindflow.analysis.artifacts import ArtifactDetector

# Create analyzers
spectral = SpectralAnalyzer(sampling_rate=256)
artifact_detector = ArtifactDetector()

# Process data
artifacts_mask = artifact_detector.detect_artifacts(
    data,
    methods=['amplitude', 'statistical', 'wavelet']
)
clean_data = artifact_detector.remove_artifacts(data, artifacts_mask)

# Compute spectral metrics
metrics = spectral.compute_all_metrics(
    clean_data,
    channel_pairs=[(0,1), (2,3)]  # Analyze specific channel pairs
)

# Access results
print(f"Alpha/Theta ratio: {metrics.band_powers['alpha']/metrics.band_powers['theta']}")
print(f"Cross-frequency coupling: {metrics.cross_frequency_coupling}")
```

## Available Scripts

### 1. scan_muse.py
Bluetooth scanner for Muse devices with two modes:
- **Single Scan Mode** (default): Scans once for nearby Muse devices
- **Continuous Scan Mode**: Continuously scans for devices until interrupted

### 2. visualize_muse.py
- Real-time visualization of EEG data
- Shows all 4 channels (TP9, AF7, AF8, TP10)
- Includes bandpass filtering and artifact removal
- Displays DMN activity and focus metrics

## Contributing

Contributions are welcome! Please feel free to submit a Pull Request. For major changes, please open an issue first to discuss what you would like to change.

## License

This project is licensed under the MIT License - see the LICENSE file for details.
