import pandas as pd
import numpy as np
from scipy.signal import butter, lfilter

# 1. Professional Bandpass Filter
def butter_bandpass_filter(data, lowcut, highcut, fs, order=3):
    nyq = 0.5 * fs
    b, a = butter(order, [lowcut/nyq, highcut/nyq], btype='band')
    return lfilter(b, a, data)

# 2. Load and get Fs
print("Cleaning medical signals...")
df = pd.read_csv('s1_sit.csv')
time_diff = pd.to_datetime(df['time']).diff().dt.total_seconds().iloc[1]
fs = 1 / time_diff 

# 3. Extract Red and Infrared
ir_raw = df['pleth_1'].values
red_raw = df['pleth_2'].values

# 4. Filter BOTH waves (Crucial for Professional SpO2)
# This removes the "Junk" so we only see the clean pulse
ir_filtered = butter_bandpass_filter(ir_raw - np.mean(ir_raw), 0.8, 4.0, fs)
red_filtered = butter_bandpass_filter(red_raw - np.mean(red_raw), 0.8, 4.0, fs)

# 5. Calculate AC (Filtered) and DC (Raw Baseline)
ac_ir = np.std(ir_filtered)
dc_ir = np.mean(ir_raw)

ac_red = np.std(red_filtered)
dc_red = np.mean(red_raw)

# 6. Final Ratio and SpO2
R = (ac_red / dc_red) / (ac_ir / dc_ir)
spo2 = 110 - (25 * R)

print("-" * 40)
print(f"Signal Quality Check (R): {R:.4f}")
print(f"PROFESSIONAL SpO2: {spo2:.2f} %")
print("-" * 40)
