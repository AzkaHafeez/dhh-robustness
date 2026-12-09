"""PANNs CNN14 (16 kHz) for M3 (frozen embeddings) and M4 (fine-tuning).

Model code is copied from https://github.com/qiuqiangkong/audioset_tagging_cnn
(pytorch/models.py, MIT licence, Kong et al., "PANNs", IEEE/ACM TASLP 2020).
Changes: the mixup branch of forward() is removed (it needs pytorch_utils, and we do not use mixup);
the spectrogram front end is kept in full precision under mixed-precision training.
Weights: Cnn14_16k_mAP=0.438.pth from https://zenodo.org/record/3987831
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchlibrosa.augmentation import SpecAugmentation
from torchlibrosa.stft import LogmelFilterBank, Spectrogram

from .base import Predictor

AUDIOSET_CLASSES = 527


def init_layer(layer):
    """Initialize a Linear or Convolutional layer."""
    nn.init.xavier_uniform_(layer.weight)
    if hasattr(layer, "bias") and layer.bias is not None:
        layer.bias.data.fill_(0.0)


def init_bn(bn):
    """Initialize a Batchnorm layer."""
    bn.bias.data.fill_(0.0)
    bn.weight.data.fill_(1.0)


class ConvBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=(3, 3), stride=(1, 1),
                               padding=(1, 1), bias=False)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=(3, 3), stride=(1, 1),
                               padding=(1, 1), bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.init_weight()

    def init_weight(self):
        init_layer(self.conv1)
        init_layer(self.conv2)
        init_bn(self.bn1)
        init_bn(self.bn2)

    def forward(self, input, pool_size=(2, 2), pool_type="avg"):
        x = F.relu_(self.bn1(self.conv1(input)))
        x = F.relu_(self.bn2(self.conv2(x)))
        if pool_type == "max":
            x = F.max_pool2d(x, kernel_size=pool_size)
        elif pool_type == "avg":
            x = F.avg_pool2d(x, kernel_size=pool_size)
        elif pool_type == "avg+max":
            x = F.avg_pool2d(x, kernel_size=pool_size) + F.max_pool2d(x, kernel_size=pool_size)
        else:
            raise Exception("Incorrect argument!")
        return x


class Cnn14_16k(nn.Module):
    def __init__(self, sample_rate=16000, window_size=512, hop_size=160, mel_bins=64,
                 fmin=50, fmax=8000, classes_num=AUDIOSET_CLASSES):
        super().__init__()
        assert sample_rate == 16000
        assert window_size == 512
        assert hop_size == 160
        assert mel_bins == 64
        assert fmin == 50
        assert fmax == 8000

        window = "hann"
        center = True
        pad_mode = "reflect"
        ref = 1.0
        amin = 1e-10
        top_db = None

        self.spectrogram_extractor = Spectrogram(
            n_fft=window_size, hop_length=hop_size, win_length=window_size, window=window,
            center=center, pad_mode=pad_mode, freeze_parameters=True)
        self.logmel_extractor = LogmelFilterBank(
            sr=sample_rate, n_fft=window_size, n_mels=mel_bins, fmin=fmin, fmax=fmax, ref=ref,
            amin=amin, top_db=top_db, freeze_parameters=True)
        self.spec_augmenter = SpecAugmentation(time_drop_width=64, time_stripes_num=2,
                                               freq_drop_width=8, freq_stripes_num=2)
        self.bn0 = nn.BatchNorm2d(64)

        self.conv_block1 = ConvBlock(in_channels=1, out_channels=64)
        self.conv_block2 = ConvBlock(in_channels=64, out_channels=128)
        self.conv_block3 = ConvBlock(in_channels=128, out_channels=256)
        self.conv_block4 = ConvBlock(in_channels=256, out_channels=512)
        self.conv_block5 = ConvBlock(in_channels=512, out_channels=1024)
        self.conv_block6 = ConvBlock(in_channels=1024, out_channels=2048)

        self.fc1 = nn.Linear(2048, 2048, bias=True)
        self.fc_audioset = nn.Linear(2048, classes_num, bias=True)
        self.init_weight()

    def init_weight(self):
        init_bn(self.bn0)
        init_layer(self.fc1)
        init_layer(self.fc_audioset)

    def forward(self, input):
        """input: (batch_size, data_length) at 16 kHz -> dict(clipwise_output, embedding)."""
        with torch.autocast(input.device.type, enabled=False):   # |STFT|^2 overflows float16 under AMP
            x = self.spectrogram_extractor(input.float())   # (batch_size, 1, time_steps, freq_bins)
            x = self.logmel_extractor(x)                    # (batch_size, 1, time_steps, mel_bins)

        x = x.transpose(1, 3)
        x = self.bn0(x)
        x = x.transpose(1, 3)

        if self.training:
            x = self.spec_augmenter(x)

        x = self.conv_block1(x, pool_size=(2, 2), pool_type="avg")
        x = F.dropout(x, p=0.2, training=self.training)
        x = self.conv_block2(x, pool_size=(2, 2), pool_type="avg")
        x = F.dropout(x, p=0.2, training=self.training)
        x = self.conv_block3(x, pool_size=(2, 2), pool_type="avg")
        x = F.dropout(x, p=0.2, training=self.training)
        x = self.conv_block4(x, pool_size=(2, 2), pool_type="avg")
        x = F.dropout(x, p=0.2, training=self.training)
        x = self.conv_block5(x, pool_size=(2, 2), pool_type="avg")
        x = F.dropout(x, p=0.2, training=self.training)
        x = self.conv_block6(x, pool_size=(1, 1), pool_type="avg")
        x = F.dropout(x, p=0.2, training=self.training)
        x = torch.mean(x, dim=3)

        (x1, _) = torch.max(x, dim=2)
        x2 = torch.mean(x, dim=2)
        x = x1 + x2
        x = F.dropout(x, p=0.5, training=self.training)
        x = F.relu_(self.fc1(x))
        embedding = F.dropout(x, p=0.5, training=self.training)
        clipwise_output = torch.sigmoid(self.fc_audioset(x))
        return {"clipwise_output": clipwise_output, "embedding": embedding}


def load_pretrained(path, device="cpu"):
    """Load AudioSet weights. Returns (model, missing_keys, unexpected_keys); both lists should be empty."""
    model = Cnn14_16k()
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    state = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
    result = model.load_state_dict(state, strict=False)
    return model.to(device).eval(), list(result.missing_keys), list(result.unexpected_keys)


def replace_head(model, n_classes=50):
    """M4: swap the 527-way AudioSet layer for a fresh Linear(2048, n_classes)."""
    model.fc_audioset = nn.Linear(2048, n_classes, bias=True)
    init_layer(model.fc_audioset)
    return model


class PannsTransfer(nn.Module):
    """M4: all CNN14 layers trainable, new linear head on the 2048-d embedding (PANNs' transfer template)."""

    def __init__(self, base=None, n_classes=50):
        super().__init__()
        self.base = base or Cnn14_16k()
        self.fc = nn.Linear(2048, n_classes, bias=True)
        init_layer(self.fc)

    def forward(self, wavs):
        return self.fc(self.base(wavs)["embedding"])


class PannsPredictor(Predictor):
    def __init__(self, model, name="m4_clean", device="cpu", batch_size=32):
        self.model = model.to(device).eval()
        self.name, self.device, self.batch_size = name, device, batch_size

    @classmethod
    def load(cls, path, **kw):
        model = PannsTransfer()
        model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        return cls(model, **kw)

    @torch.no_grad()
    def _logprob(self, wavs):
        out = []
        for i in range(0, len(wavs), self.batch_size):
            x = torch.from_numpy(np.ascontiguousarray(wavs[i:i + self.batch_size])).to(self.device)
            out.append(self.model(x).log_softmax(dim=1).cpu().numpy())
        return np.concatenate(out)
