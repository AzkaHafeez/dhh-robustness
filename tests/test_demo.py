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
    assert np.array_equal(a["heard"], b["heard"]) and a["after"] == b["after"] and a["alert"] == b["alert"]
    x = a["heard"]
    assert x.shape == (80000,) and np.abs(x).max() <= 1.0
    assert len(a["top"]) == 5 and sum(a["after"].values()) == pytest.approx(1)


def test_noise_changes_spectrogram_and_clean_is_unchanged(app, model):
    clean = app.process(tone(), add_noise=False, model=model)["heard"]
    loud = app.process(tone(), "street traffic", -5, True, model=model)["heard"]
    assert np.array_equal(clean, app.to_clip(tone()))
    noise_power = np.mean((loud - clean) ** 2)
    assert noise_power > np.mean(clean ** 2)                  # -5 dB: noise dominates


def test_alert_rule(app):
    assert app.decide([("siren", 0.9)])["fires"] and app.decide([("siren", 0.5)])["fires"]      # threshold 0.5, inclusive
    assert not app.decide([("siren", 0.49)])["fires"] and app.decide([("siren", 0.49)])["critical"]
    assert not app.decide([("rain", 0.9)])["fires"]


def card(app, sound, p, what="unchanged"):
    import ui
    return ui.alert_card({"alert": app.decide([(sound, p)]), "what": what})


def test_alert_card(app):
    assert "Alert: siren" in card(app, "siren", 0.9) and "No alert" not in card(app, "siren", 0.9)
    assert "No alert" in card(app, "siren", 0.3) and "below the 50%" in card(app, "siren", 0.3)
    assert "Not a critical sound" in card(app, "rain", 0.9)
    assert "do not rely on it in noise" in card(app, "siren", 0.9, "street traffic noise at 0 dB SNR")   # RQ3
    assert "fire and smoke" in card(app, "clock_alarm", 0.9)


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
    for name in app.available_models():
        t0 = time.perf_counter()
        out = app.process(str(examples[0]), "street traffic", -5, True, reverb="medium", clipping="0.3",
                          denoise=True, model_name=name)
        assert time.perf_counter() - t0 < 10
        assert len(out["top"]) == 5 and out["tag"] == app.MODELS[name]      # no silent fallback to another model


def test_presets_tell_the_story_of_the_talk(app):
    """Slide 15 and the landing page promise these three results."""
    import ui
    bark = ROOT / "demo" / "assets" / "examples" / "dog_01.wav"
    if not bark.exists():
        pytest.skip("run python demo/build_assets.py")
    seen = []
    for _, model_name, level in ui.PRESETS:
        r = app.process(str(bark), "street traffic", 0, level != "Clean", model_name=model_name)
        seen.append((r["top"][0][0], round(100 * r["top"][0][1]), r["alert"]["fires"]))
    assert seen == [("dog", 95, True), ("train", 45, False), ("dog", 95, True)]


def test_silent_and_missing_input_say_what_to_do(app, model):
    with pytest.raises(ValueError, match="silent"):
        app.process((16000, np.zeros(16000, np.int16)), model=model)
    with pytest.raises(ValueError, match="Upload or record"):
        app.process(None, model=model)


def test_page_without_the_demo_files_says_how_to_make_them(app, monkeypatch, tmp_path):
    pytest.importorskip("gradio")
    monkeypatch.setattr(app, "ASSETS", tmp_path)
    monkeypatch.setattr(app, "results_dir", lambda: tmp_path)
    app._load_model.cache_clear()
    assert app.available_models() == []
    config = str(app.build_ui().get_config_file())
    assert "python demo/build_assets.py" in config
    with pytest.raises(FileNotFoundError, match="build_assets"):
        app.load_model("m2_clean_f1")
