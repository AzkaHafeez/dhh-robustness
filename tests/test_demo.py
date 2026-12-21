import importlib.util

import numpy as np
import pytest

from src.models.cnn import CNN, CNNPredictor
from src.utils import ROOT, data_dir


@pytest.fixture(scope="module")
def app():
    if not ((ROOT / "demo" / "assets" / "noise_STRAFFIC.wav").exists()
            or (data_dir() / "demand" / "STRAFFIC_16k" / "STRAFFIC" / "ch01.wav").exists()):
        pytest.skip("no DEMAND noise: run python demo/build_assets.py")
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


@pytest.mark.parametrize("environment", ["street traffic", "train station", "public square", "kitchen"])
def test_every_noise_environment_loads(app, environment):
    x = app.demand_noise(app.ENVIRONMENTS[environment], seed=1)
    assert x.shape == (80000,) and np.abs(x).max() > 0


def test_every_control_and_order(app, model):
    clean = app.to_clip(tone())
    for reverb in app.REVERB:
        for clipping in app.CLIPPING:
            x, what = app.corrupt(clean, "office", 5, True, reverb, clipping, False, seed=2)
            assert x.shape == (80000,) and np.isfinite(x).all() and np.abs(x).max() <= 1.0
    x, what = app.corrupt(clean, "office", 5, True, "long", "0.3", True, seed=2)
    assert what == "long reverb + office noise at 5 dB SNR + clipped at 0.3 of peak + denoised"
    y, _ = app.corrupt(clean, "office", 5, True, "long", "0.3", True, seed=2)
    assert np.array_equal(x, y)                                   # deterministic, denoiser included
    clipped, _ = app.corrupt(clean, add_noise=False, clipping="0.15")
    assert np.abs(clipped).max() == pytest.approx(0.15 * np.abs(clean).max(), rel=1e-5)


def test_real_models_and_examples_under_10_seconds(app):
    import time
    examples = sorted((ROOT / "demo" / "assets" / "examples").glob("*.wav"))
    if not examples:
        pytest.skip("run python demo/build_assets.py")
    for name in app.MODELS:
        t0 = time.perf_counter()
        out = app.process(str(examples[0]), "street traffic", -5, True, reverb="medium", clipping="0.3",
                          denoise=True, model_name=name)
        assert time.perf_counter() - t0 < 10
        assert len(out[3]) == 5 and "model m2_" in out[4]


def test_clock_alarm_note(app):
    assert "fire and smoke" in app.alert_text([("clock_alarm", 0.9)])
