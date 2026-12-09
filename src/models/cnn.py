"""M2: log-mel CNN with four conv blocks."""
import numpy as np
import torch
from torch import nn

from .base import N_CLASSES, Predictor
from ..features.logmel import LogMel


def block(cin, cout):
    layers = []
    for c in (cin, cout):
        layers += [nn.Conv2d(c, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True)]
    return nn.Sequential(*layers, nn.AvgPool2d(2))


class CNN(nn.Module):
    def __init__(self, n_mels=64, n_classes=N_CLASSES, dropout=0.3):
        super().__init__()
        self.blocks = nn.Sequential(block(1, 32), block(32, 64), block(64, 128), block(128, 256))
        self.drop = nn.Dropout(dropout)
        self.fc = nn.Linear(256, n_classes)
        # per-mel-band statistics from the training folds, saved with the checkpoint
        self.register_buffer("mean", torch.zeros(1, 1, n_mels, 1))
        self.register_buffer("std", torch.ones(1, 1, n_mels, 1))

    def set_norm(self, logmel_train):
        self.mean.copy_(logmel_train.mean(dim=(0, 3), keepdim=True))
        self.std.copy_(logmel_train.std(dim=(0, 3), keepdim=True) + 1e-5)

    def forward(self, logmel):
        x = self.blocks((logmel - self.mean) / self.std)
        return self.fc(self.drop(x.mean(dim=(2, 3))))


class WaveCNN(nn.Module):
    """Waveforms -> logits, for the shared training loop. Only `cnn` is saved to the checkpoint."""

    def __init__(self, cnn=None):
        super().__init__()
        self.logmel = LogMel()
        self.cnn = cnn or CNN()

    def forward(self, wavs):
        with torch.autocast(wavs.device.type, enabled=False):   # the STFT needs full precision
            features = self.logmel(wavs.float())
        return self.cnn(features)


class CNNPredictor(Predictor):
    def __init__(self, model, name="m2_clean", device="cpu", batch_size=64):
        self.model = model.to(device).eval()
        self.logmel = LogMel().to(device)
        self.name, self.device, self.batch_size = name, device, batch_size

    @classmethod
    def load(cls, path, **kw):
        model = CNN()
        model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        return cls(model, **kw)

    @torch.no_grad()
    def _logprob(self, wavs):
        out = []
        for i in range(0, len(wavs), self.batch_size):
            x = torch.from_numpy(np.ascontiguousarray(wavs[i:i + self.batch_size])).to(self.device)
            out.append(self.model(self.logmel(x)).log_softmax(dim=1).cpu().numpy())
        return np.concatenate(out)
