import sys
import numpy as np
import scipy.signal
import soundfile as sf
from pathlib import Path

# Load audio
data, sr = sf.read("temp/2 person.mp3")
if len(data.shape) > 1:
    data = np.mean(data, axis=1)

# Downsample to 16kHz if needed
if sr != 16000:
    num_samples = int(len(data) * 16000 / sr)
    data = scipy.signal.resample(data, num_samples)
    sr = 16000

# Whisper segments from debug_audio:
# [0.0 -> 2.0] Did you send in your application? (Peter / Male)
# [2.0 -> 4.0] I literally just finished my MIT one. (MJ / Female)
# [4.0 -> 5.0] You?
# [5.0 -> 6.0] Same.

def get_pitch_autocorr(sig, sr, fmin=65, fmax=350):
    # Normalized autocorrelation pitch estimation
    # Window size 40ms, hop 20ms
    win_len = int(0.04 * sr)
    hop_len = int(0.02 * sr)
    pitches = []
    
    min_lag = int(sr / fmax)
    max_lag = int(sr / fmin)
    
    for i in range(0, len(sig) - win_len, hop_len):
        frame = sig[i:i+win_len]
        # remove DC
        frame = frame - np.mean(frame)
        energy = np.sum(frame ** 2)
        if energy < 1e-4:
            continue
            
        corr = np.correlate(frame, frame, mode='full')
        corr = corr[len(frame)-1:]
        
        # Search for peak between min_lag and max_lag
        lag_region = corr[min_lag:max_lag]
        if len(lag_region) == 0:
            continue
        peak_lag = min_lag + np.argmax(lag_region)
        
        # Voicing check: correlation peak should be strong
        peak_val = corr[peak_lag]
        if corr[0] > 0 and (peak_val / corr[0]) > 0.35:
            f0 = sr / peak_lag
            if fmin <= f0 <= fmax:
                pitches.append(f0)
                
    return pitches

seg1 = data[int(0.0 * sr):int(2.0 * sr)]
seg2 = data[int(2.0 * sr):int(4.0 * sr)]

p1 = get_pitch_autocorr(seg1, sr)
p2 = get_pitch_autocorr(seg2, sr)

print(f"Seg 1 (Did you send in your app?): Median Pitch = {np.median(p1) if p1 else 'None'} Hz (count={len(p1)})")
print(f"Seg 2 (Finished my MIT one): Median Pitch = {np.median(p2) if p2 else 'None'} Hz (count={len(p2)})")
