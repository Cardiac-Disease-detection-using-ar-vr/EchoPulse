import wfdb
import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import resample_poly, butter, filtfilt, iirnotch, medfilt

# 1. Load Original Data (Record 100)
record_path = 'data/mit-bih/raw/100'
record = wfdb.rdrecord(record_path)
fs_orig = 360
fs_new = 500
# Taking 3 seconds for a clear view of the baseline
sig_raw = record.p_signal[:fs_orig * 3, 0] 

# 2. Resample to 500Hz
sig_resampled = resample_poly(sig_raw, 25, 18)

# 3. Baseline Wander Removal (Median Filtering)
def apply_median_filter(data, fs):
    w1 = int(0.2 * fs) | 1 # 200ms window
    w2 = int(0.6 * fs) | 1 # 600ms window
    baseline = medfilt(medfilt(data, w1), w2)
    return data - baseline

sig_no_wander = apply_median_filter(sig_resampled, fs_new)

# 4. Bandpass Filter (STRICT ORDER 4)
nyq = 0.5 * fs_new
b_b, a_b = butter(4, [0.5/nyq, 40.0/nyq], btype='bandpass')
sig_bandpassed = filtfilt(b_b, a_b, sig_no_wander)

# 5. Notch Filter (60Hz)
b_n, a_n = iirnotch(60.0, 30.0, fs_new)
sig_final = filtfilt(b_n, a_n, sig_bandpassed)

# 6. FINAL STEP: Z-score Normalization (Required for Task 1.2)
# Formula: (x - mean) / std_deviation
mean_val = np.mean(sig_final)
std_val = np.std(sig_final)
sig_normalized = (sig_final - mean_val) / std_val

# 7. Visualization
plt.figure(figsize=(12, 8))

plt.subplot(2, 1, 1)
plt.plot(sig_resampled, color='red', alpha=0.5)
plt.title("Raw Resampled Signal (3 seconds)")
plt.grid(True, alpha=0.3)

plt.subplot(2, 1, 2)
plt.plot(sig_normalized, color='blue')
plt.title("Final Preprocessed Signal (Order 4 BP + Median + Notch + Z-Score)")
plt.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('task_1_2_final_result.png')
print("Preprocessing Complete! Final result saved to 'preprocess_100.png'")
print(f"Final Stats - Mean: {np.mean(sig_normalized):.4f}, Std: {np.std(sig_normalized):.4f}")