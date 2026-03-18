import pandas as pd
import numpy as np
from scipy.signal import butter, lfilter, find_peaks
import random

def get_windowed_vitals(filename, label, window_sec=10):
    df = pd.read_csv(filename)
    time_diff = pd.to_datetime(df['time']).diff().dt.total_seconds().iloc[1]
    fs = 1 / time_diff
    window_size = int(fs * window_sec)
    
    ir_raw = df['pleth_1'].values
    red_raw = df['pleth_2'].values
    p5_raw = df['pleth_5'].values
    
    b, a = butter(3, [0.8 / (0.5 * fs), 4.0 / (0.5 * fs)], btype='band')
    ir_f = lfilter(b, a, ir_raw - np.mean(ir_raw))
    red_f = lfilter(b, a, red_raw - np.mean(red_raw))
    p5_f = lfilter(b, a, p5_raw - np.mean(p5_raw))
    
    dataset_rows = []
    
    for start in range(0, len(df) - window_size, window_size):
        end = start + window_size
        
        w_p5_f, w_ir_f, w_red_f = p5_f[start:end], ir_f[start:end], red_f[start:end]
        
        peaks, _ = find_peaks(w_p5_f, distance=int(fs/4), prominence=np.std(w_p5_f)*0.5)
        if len(peaks) < 2: 
            continue
            
        hr = (len(peaks) / window_sec) * 60
        R = (np.std(w_red_f) / np.mean(red_raw[start:end])) / (np.std(w_ir_f) / np.mean(ir_raw[start:end]))
        spo2 = min(100, 110 - (10.5 * R))
        temp = df['temp_1'].iloc[start:end].mean()
        
        dataset_rows.append({"HR": hr, "SpO2": spo2, "Temp": temp, "Label": label})
        
    return dataset_rows

def main():
    data = []
    data.extend(get_windowed_vitals('s1_sit.csv', 0))
    data.extend(get_windowed_vitals('s1_run.csv', 1))

    for _ in range(50):
        data.append({
            "HR": random.uniform(140, 200),
            "SpO2": random.uniform(80, 89),
            "Temp": random.uniform(38.5, 40.5),
            "Label": 2
        })

    final_df = pd.DataFrame(data)
    final_df.to_csv('final_health_dataset.csv', index=False)

if __name__ == "__main__":
    main()
