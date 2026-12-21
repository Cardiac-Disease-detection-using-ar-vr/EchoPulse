import wfdb
import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import resample_poly, butter, filtfilt

# 1. Load Data
record_path = 'data/mit-bih/raw/100'
record = wfdb.rdrecord(record_path)
fs_orig, fs_new = 360, 500
sig_360 = record.p_signal[:fs_orig * 2, 0] 

# 2. Resample
sig_500 = resample_poly(sig_360, 25, 18)

# 3. Apply Order 4 Filter (The part you were missing!)
nyq = 0.5 * fs_new
b, a = butter(4, [0.5/nyq, 40.0/nyq], btype='bandpass') # HARD-CODED 4
sig_500_filtered = filtfilt(b, a, sig_500)

# 4. Plotting
plt.figure(figsize=(12, 6))
# Plotting the raw resampled in light red so you can see the difference
plt.plot(np.arange(len(sig_500))/fs_new, sig_500, color='red', alpha=0.2, label='Resampled only')
# Plotting the Order 4 filtered in Solid Blue
plt.plot(np.arange(len(sig_500_filtered))/fs_new, sig_500_filtered, color='blue', label='Resampled + Order 4 Filter')

plt.title("EchoPulse: Task 1.2 - Verified Order 4 Filtering")
plt.legend()
plt.grid(True, alpha=0.3)
plt.savefig('order4_verification.png')