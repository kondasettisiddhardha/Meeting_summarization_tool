import numpy as np
import scipy.signal
import soundfile as sf
import torch
import torchaudio.transforms as T
from sklearn.cluster import KMeans, SpectralClustering
from sklearn.preprocessing import StandardScaler

data, sr = sf.read("temp/2 person.mp3")
if len(data.shape) > 1:
    data = np.mean(data, axis=1)
if sr != 16000:
    data = scipy.signal.resample(data, int(len(data) * 16000 / sr))
    sr = 16000

segments = [
    (0.0, 2.0, "Did you send in your application?"), # MJ
    (2.0, 4.0, "I literally just finished my MIT one."), # Peter
    (4.0, 5.0, "You?"), # Peter
    (5.0, 6.0, "Same."), # MJ
    (6.0, 7.0, "You imagine if people had gone in."), # Peter
    (7.0, 8.0, "And Ned?"), # Peter
    (8.0, 11.0, "Yeah, but we have to get scholarships so that we could actually go."), # MJ
    (11.0, 13.0, "Come on, you got the scores and the grades and..."), # Peter
    (13.0, 15.0, "You think I'm being too pragmatic?"), # MJ
    (15.0, 16.0, "No, no, no, no."), # Peter
    (16.0, 18.0, "Well, kind of."), # MJ
    (18.0, 19.0, "That's okay."), # Peter
    (19.0, 20.0, "That's one of my favorite things about you."), # Peter
    (20.0, 21.0, "Really?"), # MJ
    (21.0, 22.0, "Yeah."), # Peter
    (22.0, 23.0, "Well, what are your other favorite things?"), # MJ
    (23.0, 25.0, "I love your relentless optimism."), # Peter
    (25.0, 28.0, "Yeah, I am a glass half full kind of girl."), # MJ
    (28.0, 29.0, "I really like how you're a people person."), # Peter
    (29.0, 30.0, "I love people."), # MJ
    (30.0, 31.0, "I love people."), # Peter
    (31.0, 32.0, "I love them so much.") # MJ
]

# Extract MFCC + Delta + Pitch for each segment
mfcc_t = T.MFCC(sample_rate=16000, n_mfcc=20, melkwargs={"n_fft": 400, "hop_length": 160, "n_mels": 40})
delta_t = T.ComputeDeltas()

feats = []
pitches_per_seg = []

for s, e, t in segments:
    chunk = torch.from_numpy(data[int(s*sr):int(e*sr)]).unsqueeze(0).float()
    if chunk.shape[-1] < 400:
        chunk = torch.nn.functional.pad(chunk, (0, 400 - chunk.shape[-1]))
    
    m = mfcc_t(chunk)
    d = delta_t(m)
    
    m_mean = torch.mean(m, dim=-1).squeeze(0).numpy()
    m_std = torch.std(m, dim=-1).squeeze(0).numpy()
    d_mean = torch.mean(d, dim=-1).squeeze(0).numpy()
    
    # Calculate robust pitch
    sig = chunk.squeeze(0).numpy()
    win_len = int(0.03 * sr)
    hop_len = int(0.015 * sr)
    pitches = []
    min_lag = int(sr / 350)
    max_lag = int(sr / 70)
    for i in range(0, len(sig) - win_len, hop_len):
        fr = sig[i:i+win_len]
        fr = fr - np.mean(fr)
        if np.sum(fr**2) > 1e-4:
            c = np.correlate(fr, fr, mode='full')[len(fr)-1:]
            if len(c[min_lag:max_lag]) > 0:
                p_lag = min_lag + np.argmax(c[min_lag:max_lag])
                if c[0] > 0 and (c[p_lag] / c[0]) > 0.35:
                    pitches.append(sr / p_lag)
    med_pitch = float(np.median(pitches)) if pitches else 140.0
    pitches_per_seg.append(med_pitch)
    
    feat = np.concatenate([m_mean, m_std, d_mean, [med_pitch / 100.0]])
    feats.append(feat)

feats = np.array(feats)
scaler = StandardScaler()
norm_feats = scaler.fit_transform(feats)

cl = KMeans(n_clusters=2, random_state=42, n_init=20).fit(norm_feats)
labels = cl.labels_

print("Segment Breakdown with KMeans (2 speakers):")
for idx, (s, e, t) in enumerate(segments):
    spk = labels[idx]
    print(f"[{s:.1f}->{e:.1f}] Cluster {spk} (Pitch: {pitches_per_seg[idx]:.1f}Hz): {t}")

c0_pitches = [pitches_per_seg[i] for i in range(len(segments)) if labels[i] == 0]
c1_pitches = [pitches_per_seg[i] for i in range(len(segments)) if labels[i] == 1]
print(f"\nCluster 0 median pitch: {np.median(c0_pitches):.1f} Hz")
print(f"Cluster 1 median pitch: {np.median(c1_pitches):.1f} Hz")
