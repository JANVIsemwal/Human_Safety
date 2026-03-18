import pandas as pd
import numpy as np
from scipy.signal import butter, lfilter, find_peaks

def butter_bandpass_filter(data, lowcut, highcut, fs, order=3):
    nyq = 0.5 * fs
    b, a = butter(order, [lowcut/nyq, highcut/nyq], btype='band')
    return lfilter(b, a, data)

df = pd.read_csv('s1_run.csv')
time_diff = pd.to_datetime(df['time']).diff().dt.total_seconds().iloc[1]
fs = 1 / time_diff 

print(f"Professional Deep Scan (Scaled) - Subject 1")
print("-" * 40)

for col in ['pleth_1', 'pleth_2', 'pleth_3', 'pleth_4', 'pleth_5', 'pleth_6']:
    # 1. CENTER the signal (Professional Normalization)
    raw_signal = df[col].values
    centered = raw_signal - np.mean(raw_signal)
    
    # 2. Filter the centered signal
    filtered = butter_bandpass_filter(centered, 0.8, 4.0, fs)
    
    # 3. Find peaks (Use Prominence for robustness)
    p_peaks, _ = find_peaks(filtered, distance=int(fs/4), prominence=np.std(filtered)*0.5)
    
    if len(p_peaks) > 50:
        bpm = (len(p_peaks) / (len(df) / fs)) * 60
        print(f"Channel {col}: ✅ SUCCESS! Found {len(p_peaks)} beats -> {bpm:.2f} BPM")
    else:
        print(f"Channel {col}: ❌ No pulse in {col}")

print("-" * 40)
