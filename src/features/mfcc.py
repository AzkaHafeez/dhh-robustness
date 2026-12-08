"""MFCC + delta + delta-delta, summarised as mean and SD over time (120-d)."""
import librosa
import numpy as np
from joblib import Parallel, delayed

from ..utils import load_config


def mfcc_vector(wav, sr, c):
    m = librosa.feature.mfcc(y=wav, sr=sr, n_mfcc=c["n_mfcc"], n_fft=c["n_fft"], hop_length=c["hop"])
    f = np.vstack([m, librosa.feature.delta(m), librosa.feature.delta(m, order=2)])
    return np.concatenate([f.mean(axis=1), f.std(axis=1)]).astype(np.float32)


def mfcc_features(wavs, cfg=None, n_jobs=-1):
    cfg = cfg or load_config()
    return np.stack(Parallel(n_jobs=n_jobs)(
        delayed(mfcc_vector)(w, cfg["sample_rate"], cfg["mfcc"]) for w in wavs))
