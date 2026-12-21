import wfdb
import matplotlib.pyplot as plt
import os

# Path to your data (WITHOUT the .dat/.hea extension)
record_path = 'data/mit-bih/raw/100'

# 1. Check if the files are actually there
if not os.path.exists(record_path + '.dat'):
    print(f"ERROR: Could not find {record_path}.dat")
    print("Make sure 100.dat, 100.hea, and 100.atr are in data/mit-bih/raw/")
else:
    try:
        # 2. Read the record and annotations
        record = wfdb.rdrecord(record_path)
        ann = wfdb.rdann(record_path, 'atr')
        
        print(f"Successfully loaded Record 100!")
        print(f"Frequency: {record.fs} Hz")
        print(f"Leads: {record.sig_name}")

        # 3. Create the plot (first 1000 samples = ~2.7 seconds)
        plt.figure(figsize=(12, 5))
        plt.plot(record.p_signal[:1000, 0], color='crimson', linewidth=1.5)
        
        plt.title("EchoPulse Phase 1: Raw ECG Signal (Record 100)")
        plt.xlabel("Samples")
        plt.ylabel("Voltage (mV)")
        plt.grid(True, linestyle='--', alpha=0.7)
        
        # 4. Save the file instead of showing it
        output_file = 'my_heartbeat.png'
        plt.savefig(output_file)
        print(f"\nSUCCESS! Plot saved as '{output_file}'")
        print("Click the new file in your sidebar to see your heartbeat!")

    except Exception as e:
        print(f"An error occurred: {e}")