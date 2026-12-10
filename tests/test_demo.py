import importlib.util

import numpy as np
import pytest

from src.models.cnn import CNN, CNNPredictor
from src.utils import ROOT, data_dir


@pytest.fixture(scope="module")
def app():
    if not (data_dir() / "demand" / "STRAFFIC_16k" / "STRAFFIC" / "ch01.wav").exists():
        pytest.skip("DEMAND noise not on this machine")
    spec = importlib.util.spec_from_file_location("demo_app", ROOT / "demo" / "app.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def model():
    import torch
    torch.manual_seed(0)
    return CNNPredictor(CNN()), 1.5, "toy"


def tone(sr=22050, seconds=6.0):
    t = np.arange(int(sr * seconds)) / sr
    return sr, (0.3 * np.sin(2 * np.pi * 880 * t) * 32767).astype(np.int16)   # int16 like a microphone


def test_same_input_same_output(app, model):
    a = app.process(tone(), "street traffic", 0, True, seed=3, model=model)
    b = app.process(tone(), "street traffic", 0, True, seed=3, model=model)
    assert np.array_equal(a[2][1], b[2][1]) and a[3] == b[3] and a[4] == b[4]
    sr, x = a[2]
    assert sr == 16000 and x.shape == (80000,) and np.abs(x).max() <= 1.0
    assert len(a[3]) == 5 and sum(a[3].values()) <= 1.0 + 1e-6


def test_noise_changes_spectrogram_and_clean_is_unchanged(app, model):
    clean = app.process(tone(), add_noise=False, model=model)[2][1]
    loud = app.process(tone(), "street traffic", -5, True, model=model)[2][1]
    assert np.array_equal(clean, app.to_clip(tone()))
    noise_power = np.mean((loud - clean) ** 2)
    assert noise_power > np.mean(clean ** 2)                  # -5 dB: noise dominates


def test_alert_card(app):
    assert app.alert_text([("siren", 0.9)]).startswith("### ALERT")
    assert app.alert_text([("siren", 0.3)]).startswith("### No alert")
    assert "not a critical sound" in app.alert_text([("rain", 0.9)])
