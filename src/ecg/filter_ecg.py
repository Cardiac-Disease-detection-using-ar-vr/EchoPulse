import wfdb
import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import butter, filtfilt

def bandpass_filter(data, lowcut, highcut, fs, order=4):
    nyq = 0.5 * fs
    low = lowcut / nyq
    high = highcut / nyq
    b, a = butter(order, [low, high], btype='bandpass')
    return filtfilt(b, a, data)

# 1. Load the raw data again
record_path = 'data/mit-bih/raw/100'
record = wfdb.rdrecord(record_path)
raw_signal = record.p_signal[:1000, 0]
fs = record.fs

# 2. Apply the Filter (0.5Hz to 40Hz)
clean_signal = bandpass_filter(raw_signal, 0.5, 40.0, fs)

# 3. Plot Comparison
plt.figure(figsize=(12, 8))

plt.subplot(2, 1, 1)
plt.plot(raw_signal, color='red', alpha=0.5)
plt.title("Before: Raw Signal (with noise)")
plt.grid(True)

plt.subplot(2, 1, 2)
plt.plot(clean_signal, color='green')
plt.title("After: Filtered Signal (0.5Hz - 40Hz)")
plt.grid(True)

plt.tight_layout()
plt.savefig('filtered_heartbeat.png')
print("Filtering complete! Open 'filtered_heartbeat.png' to see the difference.")