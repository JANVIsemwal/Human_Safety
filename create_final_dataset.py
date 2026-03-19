import pandas as pd
import numpy as np
from scipy.signal import butter, lfilter, find_peaks
import random

def get_windowed_vitals(filename, label, is_trekking, window_sec=10):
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
        
        dataset_rows.append({"HR": hr, "SpO2": spo2, "Temp": temp, "Is_Trekking": is_trekking, "Label": label})
        
    return dataset_rows

def main():
    data = []
    # 1. Base Normal Context Data (Always good to keep for baseline)
    data.extend(get_windowed_vitals('s1_sit.csv', label=0, is_trekking=0))
    data.extend(get_windowed_vitals('s1_run.csv', label=1, is_trekking=0))
    
    for _ in range(30):
        data.append({"HR": random.uniform(140, 200), "SpO2": random.uniform(80, 89), "Temp": random.uniform(38.5, 40.5), "Is_Trekking": 0, "Label": 2})

    # =================================================================
    # 2. PROFESSIONAL TREKKING DATA (Clinical Thresholds for Altitude/Cardio)
    # =================================================================
    
    # 🟢 GREEN (Safe Trekker)
    # At altitude, HR can safely hit 150 BPM. SpO2 naturally drops to 90-95% safely.
    for _ in range(150):
        data.append({"HR": random.uniform(80, 150), "SpO2": random.uniform(90.0, 100.0), "Temp": random.uniform(35.5, 38.0), "Is_Trekking": 1, "Label": 0})
    
    # 🟡 YELLOW (Struggling Trekker / Warning)
    # Symptoms: Mild Altitude Sickness (SpO2 85-89%), Exhaustion (HR 151-170), Minor Hypothermia (<35.5C)
    for _ in range(100):
        # Exhaustion (HR too high)
        data.append({"HR": random.uniform(151, 169), "SpO2": random.uniform(88.0, 95.0), "Temp": random.uniform(36.0, 38.0), "Is_Trekking": 1, "Label": 1})
        # Mild Altitude Sickness (SpO2 drops)
        data.append({"HR": random.uniform(100, 150), "SpO2": random.uniform(85.0, 89.9), "Temp": random.uniform(36.0, 37.5), "Is_Trekking": 1, "Label": 1})
        # Minor Hypothermia / Heat Exhaustion
        temp_warn = random.choice([random.uniform(34.0, 35.4), random.uniform(38.1, 39.5)])
        data.append({"HR": random.uniform(100, 140), "SpO2": random.uniform(90.0, 95.0), "Temp": temp_warn, "Is_Trekking": 1, "Label": 1})

    # 🔴 RED (Critical Emergency / Rescue Required)
    # Symptoms: Severe Hypoxia (<85%), Cardiac Event (>170 or <50 BPM), Severe Hypothermia (<34C)
    for _ in range(100):
        # Severe Altitude Sickness (HAPE/HACE)
        data.append({"HR": random.uniform(120, 180), "SpO2": random.uniform(70.0, 84.9), "Temp": random.uniform(35.0, 38.0), "Is_Trekking": 1, "Label": 2})
        # Cardiac Event
        hr_crit = random.choice([random.uniform(30, 50), random.uniform(170, 220)])
        data.append({"HR": hr_crit, "SpO2": random.uniform(85.0, 95.0), "Temp": random.uniform(36.0, 38.0), "Is_Trekking": 1, "Label": 2})
        # Severe Hypothermia or Heat Stroke
        temp_crit = random.choice([random.uniform(30.0, 33.9), random.uniform(39.6, 42.0)])
        data.append({"HR": random.uniform(90, 160), "SpO2": random.uniform(85.0, 95.0), "Temp": temp_crit, "Is_Trekking": 1, "Label": 2})

    final_df = pd.DataFrame(data)
    final_df.to_csv('final_health_dataset.csv', index=False)
    print(f"Generated Professional Trekker Dataset ({len(final_df)} rows)")

if __name__ == "__main__":
    main()
