import numpy as np
import pytest

pytest.importorskip("noisereduce")

from src.denoise.spectral_gate import denoise, denoise_set, settings  # noqa: E402

SR = 16000


def tone_in_noise(seed=0, snr_db=0.0):
    t = np.arange(80000) / SR
    tone = 0.3 * np.sin(2 * np.pi * 1000 * t) * (t > 1.5) * (t < 3.5)   # a beep in the middle
    noise = np.random.default_rng(seed).standard_normal(80000)
    noise *= np.sqrt(np.mean(tone[(t > 1.5) & (t < 3.5)] ** 2)) / np.std(noise) / 10 ** (snr_db / 20)
    return tone.astype(np.float32), (tone + noise).astype(np.float32)


def test_shape_dtype_and_range():
    _, x = tone_in_noise()
    y = denoise(x)
    assert y.shape == x.shape and y.dtype == np.float32
    assert np.isfinite(y).all() and np.abs(y).max() <= 1.0


def test_deterministic():
    _, x = tone_in_noise(1)
    assert np.array_equal(denoise(x), denoise(x))


def test_reduces_stationary_noise_and_keeps_the_tone():
    tone, x = tone_in_noise(2)
    y = denoise(x).astype(np.float64)
    quiet = np.r_[0:20000, 60000:80000]                  # no tone here: only noise before denoising
    assert np.sqrt(np.mean(y[quiet] ** 2)) < 0.5 * np.sqrt(np.mean(x[quiet].astype(np.float64) ** 2))
    err_before = np.mean((x - tone) ** 2)
    err_after = np.mean((y - tone) ** 2)
    assert err_after < err_before


def test_loud_input_is_peak_limited():
    _, x = tone_in_noise(3)
    y = denoise(x / np.abs(x).max())
    assert np.abs(y).max() <= 1.0


def test_batch_and_settings():
    _, x = tone_in_noise(4)
    out = denoise_set(np.stack([x, x]))
    assert out.shape == (2, 80000) and np.array_equal(out[0], out[1])
    s = settings()
    assert s["stationary"] is False and "noisereduce" in s and "n_fft" in s
