"""Log-mel spectrogram: (N, samples) -> (N, 1, n_mels, frames)."""
import torch
import torchaudio

from ..utils import load_config


class LogMel(torch.nn.Module):
    def __init__(self, cfg=None):
        super().__init__()
        cfg = cfg or load_config()
        c = cfg["logmel"]
        self.mel = torchaudio.transforms.MelSpectrogram(
            sample_rate=cfg["sample_rate"], n_fft=c["n_fft"], hop_length=c["hop"], n_mels=c["n_mels"])

    def forward(self, wavs):
        return torch.log(self.mel(wavs) + 1e-6).unsqueeze(1)
