import wfdb
import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import resample_poly, butter, filtfilt, iirnotch

# 1. Load Original Data
record_path = 'data/mit-bih/raw/100'
record = wfdb.rdrecord(record_path)
fs_orig = 360
fs_new = 500
sig_360 = record.p_signal[:fs_orig * 2, 0] 

# 2. Resample to 500Hz
sig_500 = resample_poly(sig_360, up=25, down=18)

# 3. Bandpass Filter (STRICT ORDER 4)
nyq = 0.5 * fs_new
low, high = 0.5 / nyq, 40.0 / nyq
b_b, a_b = butter(4, [low, high], btype='bandpass') # Order 4 as requested
sig_bandpassed = filtfilt(b_b, a_b, sig_500)

# 4. Notch Filter (60Hz Powerline Removal)
# We apply this to the already bandpassed 500Hz signal
f0 = 60.0  # Frequency to remove
Q = 30.0   # Quality factor (Standard for medical ECG)
b_n, a_n = iirnotch(f0, Q, fs_new)
sig_final = filtfilt(b_n, a_n, sig_bandpassed)

# 5. Visualization
plt.figure(figsize=(12, 6))
plt.plot(sig_500, color='red', alpha=0.2, label='Resampled Raw')
plt.plot(sig_final, color='darkgreen', label='Final: Order 4 BP + 60Hz Notch')
plt.title("EchoPulse: Task 1.2 - Final Cleaned Signal (Record 100)")
plt.xlabel("Samples (at 500Hz)")
plt.ylabel("Voltage (mV)")
plt.legend()
plt.grid(True, alpha=0.3)

plt.savefig('final_cleaned_100.png')
print("Filtering Complete: Bandpass (Order 4) and Notch (60Hz) applied.")