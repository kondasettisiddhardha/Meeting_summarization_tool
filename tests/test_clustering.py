import numpy as np
import scipy.signal
import soundfile as sf
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import StandardScaler, normalize

data, sr = sf.read("temp/2 person.mp3")
if len(data.shape) > 1:
    data = np.mean(data, axis=1)
if sr != 16000:
    num_samples = int(len(data) * 16000 / sr)
    data = scipy.signal.resample(data, num_samples)
    sr = 16000

# Whisper segments
segments = [
    (0.0, 2.0, "Did you send in your application?"),
    (2.0, 4.0, "I literally just finished my MIT one."),
    (4.0, 5.0, "You?"),
    (5.0, 6.0, "Same."),
    (6.0, 7.0, "You imagine if people had gone in."),
    (7.0, 8.0, "And Ned?"),
    (8.0, 11.0, "Yeah, but we have to get scholarships so that we could actually go."),
    (11.0, 13.0, "Come on, you got the scores and the grades and..."),
    (13.0, 15.0, "You think I'm being too pragmatic?"),
    (15.0, 16.0, "No, no, no, no."),
    (16.0, 18.0, "Well, kind of."),
    (18.0, 19.0, "That's okay."),
    (19.0, 20.0, "That's one of my favorite things about you."),
    (20.0, 21.0, "Really?"),
    (21.0, 22.0, "Yeah."),
    (22.0, 23.0, "Well, what are your other favorite things?"),
    (23.0, 25.0, "I love your relentless optimism."),
    (25.0, 28.0, "Yeah, I am a glass half full kind of girl."),
    (28.0, 29.0, "I really like how you're a people person."),
    (29.0, 30.0, "I love people."),
    (30.0, 31.0, "I love people."),
    (31.0, 32.0, "I love them so much.")
]

# Let's check pyannote or speechbrain embeddings or acoustic features
import torch
import torchaudio.transforms as T

mfcc_trans = T.MFCC(sample_rate=16000, n_mfcc=20, melkwargs={"n_fft": 400, "hop_length": 160, "n_mels": 40})

feats = []
for start, end, text in segments:
    s_samp = int(start * sr)
    e_samp = int(end * sr)
    chunk = torch.from_numpy(data[s_samp:e_samp]).unsqueeze(0).float()
    if chunk.shape[-1] < 400:
        chunk = torch.nn.functional.pad(chunk, (0, 400 - chunk.shape[-1]))
    m = mfcc_trans(chunk)
    # mean and std
    m_mean = torch.mean(m, dim=-1).squeeze(0).numpy()
    m_std = torch.std(m, dim=-1).squeeze(0).numpy()
    feats.append(np.concatenate([m_mean, m_std]))

feats = np.array(feats)
scaler = StandardScaler()
norm_feats = scaler.fit_transform(feats)

# Cluster into 2 speakers
cl = KMeans(n_clusters=2, random_state=42, n_init=10).fit(norm_feats)
print("KMeans clusters:", cl.labels_)

cl_agg = AgglomerativeClustering(n_clusters=2, metric="euclidean", linkage="ward").fit(norm_feats)
print("Agglomerative Ward clusters:", cl_agg.labels_)
