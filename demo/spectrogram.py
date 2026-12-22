"""A log-mel spectrogram as a small greyscale PNG, with the axis marks to put beside it."""
import base64
import io

import numpy as np

LOW, HIGH = -60.0, 30.0             # dB, the same for every picture, so two pictures can be compared


def mel_db(x, sr, cfg):
    import librosa
    mel = librosa.feature.melspectrogram(y=x, sr=sr, n_fft=cfg["n_fft"], hop_length=cfg["hop"], n_mels=cfg["n_mels"])
    return librosa.power_to_db(mel, ref=1.0, top_db=None)


def picture(x, sr, cfg):
    """-> data URI of the PNG: time across, low pitches at the bottom, brighter is louder."""
    from PIL import Image
    t = np.clip((mel_db(x, sr, cfg)[::-1] - LOW) / (HIGH - LOW), 0, 1) ** 1.6
    grey = (14 + t[..., None] * np.array([234, 234, 230])).astype(np.uint8)
    out = io.BytesIO()
    Image.fromarray(grey).save(out, "PNG")
    return "data:image/png;base64," + base64.b64encode(out.getvalue()).decode()


def pitch_marks(sr, cfg, hz=(500, 1000, 2000, 4000)):
    """-> [(label, height from the bottom, 0 to 1)] on the mel scale of the picture."""
    import librosa
    top = librosa.hz_to_mel(sr / 2)
    return [(f"{f // 1000} kHz" if f >= 1000 else f"{f} Hz", float(librosa.hz_to_mel(f) / top)) for f in hz]
