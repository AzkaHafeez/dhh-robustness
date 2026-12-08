import numpy as np
import pandas as pd
import pytest

from src.corrupt import add_noise_snr, add_reverb, apply, hard_clip, overlap
from src.corrupt.assets import Assets
from src.corrupt.noise import active_rms, noise_gain, rms
from src.corrupt.overlap import interferer_gain
from src.corrupt.reverb import estimate_rt60
from src.utils import ROOT

SNRS = [20, 10, 5, 0, -5]


@pytest.fixture(scope="module")
def clips(esc50):
    wavs, _ = esc50
    return wavs[np.random.default_rng(0).choice(len(wavs), 100, replace=False)]


def recovered(mix, sig, added, gain):
    """Undo the peak limiter and return the component that was added to `sig`."""
    full = sig + gain * added
    peak = max(np.abs(full).max(), 1.0)
    return mix.astype(np.float64) * peak - sig


@pytest.mark.parametrize("snr", SNRS)
def test_snr_within_tolerance(clips, snr):
    rng = np.random.default_rng(1)
    for sig in clips:
        noise = rng.standard_normal(len(sig)).astype(np.float32) * 0.1
        x = add_noise_snr(sig, noise, snr)
        n = recovered(x, sig, noise, noise_gain(sig, noise, snr))
        assert abs(20 * np.log10(active_rms(sig) / rms(n)) - snr) < 0.1
        assert np.abs(x).max() <= 1.0 and np.isfinite(x).all()


@pytest.mark.parametrize("tir", [5, 0, -5])
def test_overlap_ratio(clips, tir):
    for target, other in zip(clips, np.roll(clips, 1, axis=0)):
        x = overlap(target, other, tir)
        added = recovered(x, target, other, interferer_gain(target, other, tir))
        # active_rms of the scaled interferer, measured on the mixture residual
        assert abs(20 * np.log10(active_rms(target) / active_rms(added)) - tir) < 0.1
        assert np.isfinite(x).all() and np.abs(x).max() <= 1.0


@pytest.mark.parametrize("level", [0.5, 0.3, 0.15, 0.08])
def test_clip_peak(clips, level):
    for sig in clips:
        x = hard_clip(sig, level)
        assert np.abs(x).max() == pytest.approx(level * np.abs(sig).max(), rel=1e-5)


def test_clipped_fraction_rises(clips):
    frac = [np.mean([np.mean(np.abs(hard_clip(s, v)) >= v * np.abs(s).max() * 0.999) for s in clips])
            for v in [0.5, 0.3, 0.15, 0.08]]
    assert frac == sorted(frac)


def synthetic_rir(rt60, sr=16000):
    t = np.arange(int(rt60 * sr * 1.5)) / sr
    h = np.random.default_rng(2).standard_normal(len(t)) * 10 ** (-3 * t / rt60)
    h[0] = 5.0
    return h


@pytest.mark.parametrize("rt60", [0.2, 0.5, 1.0])
def test_rt60_estimate(rt60):
    assert estimate_rt60(synthetic_rir(rt60)) == pytest.approx(rt60, rel=0.2)


@pytest.mark.parametrize("floor_db", [-40, -55])
def test_rt60_ignores_noise_floor(floor_db):
    h = synthetic_rir(0.5)
    h = np.r_[h, np.zeros(32000)]
    amp = np.sqrt(np.mean(h[:320] ** 2)) * 10 ** (floor_db / 20)
    h = h + np.random.default_rng(3).standard_normal(len(h)) * amp
    assert estimate_rt60(h) == pytest.approx(0.5, rel=0.25)


def test_reverb_length_and_loudness(clips):
    for sig in clips[:20]:
        x = add_reverb(sig, synthetic_rir(0.5))
        assert len(x) == len(sig) and np.isfinite(x).all() and np.abs(x).max() <= 1.0
        if np.abs(x).max() < 0.999:
            assert rms(x) == pytest.approx(rms(sig), rel=1e-3)


def test_manifest_rows_are_reproducible(esc50):
    path = ROOT / "manifests" / "test_manifest_fold1.csv"
    if not path.exists():
        pytest.skip("manifests not built")
    wavs, meta = esc50
    lookup = dict(zip(meta.filename, wavs))
    man = pd.read_csv(path, dtype={"level": str})
    for row in man.iloc[:64].to_dict("records"):   # 4 clips x 16 conditions
        a = apply(lookup[row["clip_id"]], row, Assets(lookup))
        b = apply(lookup[row["clip_id"]], row, Assets(lookup))
        assert np.array_equal(a, b), row
        assert len(a) == 80000 and a.dtype == np.float32 and np.isfinite(a).all()
